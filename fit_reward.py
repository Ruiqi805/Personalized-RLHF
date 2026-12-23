"""Fit the PRISM feature map, then the grouped NPMLE prior used by GRPO."""

import argparse
import json
import os
from pathlib import Path

import encoder
import numpy as np
import torch
from grpg import fit_grpg, pack_users, random_init
from policy import BASE, CFG
from prepare import extract, inputs
from reward import ROOT, sha
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

OUT = Path(os.environ.get("PRISM_WORK", ROOT / "work")) / "reward"
SEED, STEPS, BATCH_SIZE, LR = 42, 6000, 32, 0.01


@torch.no_grad()
def metrics(projection, betas, diffs, user_ids):
    logits = (projection(diffs) * betas(user_ids)).sum(1)
    assert torch.isfinite(logits).all()
    correct, ties = int((logits > 0).sum()), int((logits == 0).sum())
    return {
        "pairs": len(logits),
        "correct": correct,
        "ties": ties,
        "accuracy": (correct + 0.5 * ties) / len(logits),
        "loss": F.softplus(-logits).mean().item(),
    }


def optimize(projection, betas, diffs, user_ids, *, learning_rate=LR):
    optimizer = torch.optim.SGD([*projection.parameters(), *betas.parameters()], lr=learning_rate)
    rng = torch.Generator().manual_seed(SEED)
    step = 0
    while step < STEPS:
        for indices in torch.randperm(len(diffs), generator=rng).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            margin = (projection(diffs[indices]) * betas(user_ids[indices])).sum(1)
            F.softplus(-margin).mean().backward()
            optimizer.step()
            step += 1
            if step == STEPS:
                break
    return step


def init_model(users):
    torch.manual_seed(SEED)
    model, tok = encoder.make_model(BASE, len(users))
    model.betas = torch.nn.Embedding(len(users), 32)
    torch.nn.init.normal_(model.betas.weight, std=32**-0.5)
    return model, tok


def fit_map(model, hidden, meta):
    owners, _, _, a, b = meta
    names, ids = np.unique(owners, return_inverse=True)
    assert len(names) == model.betas.num_embeddings
    ids = torch.as_tensor(ids, dtype=torch.long)
    projection, betas = model.projection.cpu(), model.betas.cpu()
    diffs = hidden[a] - hidden[b]
    initial = metrics(projection, betas, diffs, ids)
    count = optimize(projection, betas, diffs, ids)
    final = metrics(projection, betas, diffs, ids)
    assert count == STEPS and final["loss"] < initial["loss"]
    W = projection.weight.detach().double().numpy()
    phi = hidden.double().numpy() @ W.T
    return {"projection": W, "x": phi[a] - phi[b], "user": owners}, {
        "initial": initial,
        "final": final,
        "updates": count,
    }


def rfm():
    assert sha(next(BASE.glob("*.safetensors"))) == CFG["weights_sha256"]
    texts, meta = inputs("train")
    model, tok = init_model(np.unique(meta[0]))
    model.cuda().eval()
    hidden = extract(model, tok, texts).clone()
    arrays, report = fit_map(model, hidden, meta)
    np.savez_compressed(OUT / "train.npz", **arrays)
    (OUT / "rfm.json").write_text(json.dumps(report, indent=2))
    print(report)


def fit_prior(x, user, **settings):
    panel = pack_users(x, user)
    # Last stream after the split and five fold-specific streams in the experiment.
    seed = int(np.random.SeedSequence(0).spawn(7)[-1].generate_state(1)[0])
    initial = random_init(64, 32, 1.0, seed)
    with threadpool_limits(limits=1):
        return fit_grpg(
            panel.x,
            panel.y,
            panel.mask,
            radius=1.0,
            initial_particles=initial,
            n_particles=64,
            **settings,
        )


def grpg():
    with np.load(OUT / "train.npz", allow_pickle=False) as f:
        assert f["x"].shape == (6229, 32) and len(np.unique(f["user"])) == 280
        result = fit_prior(f["x"], f["user"])
        assert result.weight_solver_success.all()
        path = OUT / "prior.npz"
        np.savez_compressed(
            path, particles=result.particles, weights=result.weights, projection=f["projection"]
        )
    report = {
        "sha256": sha(path),
        "updates": int(result.support_updates),
        "outer_converged": bool(result.converged),
        "nll": result.nll_history.tolist(),
        "weight_kkt": result.weight_kkt_history.tolist(),
    }
    (OUT / "grpg.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["rfm", "grpg"])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    {"rfm": rfm, "grpg": grpg}[args.stage]()
