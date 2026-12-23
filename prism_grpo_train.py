"""PRISM GRPG -> online GRPO. Single-process resumable, offline, no external judges."""

import gc
import json
import math
import os
import shutil
import time
from datetime import datetime
from hashlib import file_digest

import encoder as prism
import numpy as np
from filelock import FileLock
from learn import answers, generate, mem, restore, update_one
from policy import BASE, load_policy, render, torch
from prism_policy_data import (
    ARM,
    C,
    D,
    G,
    context,
    digest,
    dump,
    episodes,
    features,
    groups,
    messages,
    plan,
    read,
    rm,
    rows,
    schedule,
    sha,
    version,
)
from prism_replay import Replay
from safetensors.torch import load_file, save_file

STOP = C["stop_step"]
assert STOP == 100
FAST = True


@torch.inference_mode()
def prepare_rollouts(actor, prompts, s, batch):
    work = []
    for i, x in enumerate(batch):
        p = prompts[schedule[s - 1][i]]
        f = D / "rollouts" / f"{s:03d}" / f"{i:02d}.json"
        if not f.exists():
            work.append((i, p, C["seed"] + 100 * s + i))
    if not work:
        return
    assert (G["group"], G["temperature"], G["top_p"], G["top_k"]) == (8, 1.0, 1.0, 0)
    assert max(len(p) for _, p, _ in work) + G["max_completion"] <= 6144
    actor.eval()
    torch.cuda.empty_cache()
    slots = min(4, len(work))
    progress(
        "parallel_rollout", step=s, completed=s - 1, pending=len(work), parallel_answers=8 * slots
    )
    runner = Replay(actor, 8 * slots)
    for n, (i, ys, elapsed) in enumerate(
        runner.batches(work, G["max_completion"], actor.generation_config.eos_token_id)
    ):
        p = prompts[schedule[s - 1][i]]
        assert len(ys) == 8 and all(0 < len(y) <= G["max_completion"] for y in ys)
        f = D / "rollouts" / f"{s:03d}" / f"{i:02d}.json"
        dump(
            f,
            {
                "version": version,
                "target": batch[i]["target"],
                "prompt": digest(p),
                "ys": ys,
                "seconds": elapsed,
                "backend": "cuda_graph",
                "parallel": 8 * slots,
            },
        )
        progress(
            "sampled",
            step=s,
            completed=s - 1,
            group=i + 1,
            pending=len(work) - n - 1,
            peak=mem(),
            tokens=sum(map(len, ys)),
            longest=max(map(len, ys)),
            seconds=elapsed,
        )
        if (D / "pause").exists():
            break
    del runner


def fast_update(actor, tok, ads, w, z, rewards, count):
    # An OOM can leave partial accumulated gradients. Restore the pre-group state before retrying.
    snapshot = [p.grad.detach().clone() if p.grad is not None else None for p in w.values()]
    for budget, n in [(10500, 8), (4096, 4), (1, 1)]:
        try:
            return update_one(
                actor, tok, ads, z, rewards, count, token_budget=budget, max_replies=n
            )
        except torch.cuda.OutOfMemoryError:
            if n == 1:
                raise
        for p in w.values():
            p.grad = None
        gc.collect()
        torch.cuda.empty_cache()
        for p, v in zip(w.values(), snapshot):
            p.grad = None if v is None else v.clone()
        print("Lowering reply microbatch after OOM", budget, flush=True)


def progress(status, **details):
    rec = dict(
        status=status,
        pid=os.getpid(),
        time=datetime.now().isoformat(timespec="seconds"),
        version=version,
        **details,
    )
    dump(D / "progress.json", rec)
    print(json.dumps(rec), flush=True)


def chk():
    with next(BASE.glob("*.safetensors")).open("rb") as f:
        assert file_digest(f, "sha256").hexdigest() == C["weights_sha256"]
    if (D / "plan.json").is_file():
        assert read(D / "plan.json") == plan
    else:
        dump(D / "plan.json", plan)


def scorer():
    train = features("train")
    np.testing.assert_array_equal([r["user_id"] for r in rows], train["user"])
    diff = train["x"]
    model, tok = prism.load_frozen_map(rm)
    np.testing.assert_array_equal(
        model.projection.weight.detach().cpu().double().numpy(), rm.projection
    )
    model.cuda().eval()
    assert all(not p.requires_grad for p in model.parameters())

    @torch.inference_mode()
    def score(x, texts, budget):
        enc = prism.encode(tok, [(context(x["target"]), a) for a in texts])
        ids = sorted(range(len(enc)), key=lambda i: -len(enc[i]))
        hidden = prism.features_for(model.last_token_hidden, enc, ids, budget)
        phi = rm.project(hidden.cpu().double().numpy()[np.argsort(ids)])
        post = rm.posterior(diff[x["history"]])
        scores = rm.utility(phi, post)
        assert len(scores) == 8 and np.isfinite(scores).all()
        return scores.tolist()

    return score


def cached_group(actor, tok, score, step, i, x, p):
    f = D / "rollouts" / f"{step:03d}" / f"{i:02d}.json"
    if not f.exists():
        start = time.time()
        ys = generate(actor, tok, p, G["group"], C["seed"] + 100 * step + i)
        assert len(ys) == 8 and all(0 < len(y) <= G["max_completion"] for y in ys)
        dump(
            f,
            {
                "version": version,
                "target": x["target"],
                "prompt": digest(p),
                "ys": ys,
                "seconds": time.time() - start,
            },
        )
    z = read(f)
    assert z["version"] == version and z["target"] == x["target"] and z["prompt"] == digest(p)
    if "scores" not in z:
        texts = answers(tok, z["ys"])
        for budget in [6144, 3072, 1]:
            try:
                z["scores"] = score(x, texts, budget)
                break
            except torch.cuda.OutOfMemoryError:
                if budget == 1:
                    raise
            gc.collect()
            torch.cuda.empty_cache()
        dump(f, z)
    return {"p": p, "ys": z["ys"]}, z["scores"]


def main():
    chk()
    state = D / "latest.pt"
    step = 0
    if state.is_file():
        prev = torch.load(state, weights_only=True, map_location="cpu")
        assert prev["version"] == version
        step = prev["step"]
        if step == STOP:
            return verify()
    actor, tok, ads, w = load_policy(ARM)
    assert len(ads) == 96 and sum(p.numel() for p in w.values()) == 12779520
    assert {id(p) for p in actor.parameters() if p.requires_grad} == set(map(id, w.values()))
    opt = torch.optim.AdamW(
        w.values(),
        lr=G["lr"],
        betas=tuple(G["betas"]),
        eps=G["eps"],
        weight_decay=G["weight_decay"],
    )
    if step:
        restore(w, prev["adapter"])
        opt.load_state_dict(prev["opt"])
        del prev
    prompts = [tok.encode(render(tok, messages(x)), add_special_tokens=False) for x in episodes]
    lengths = list(map(len, prompts))
    assert max(lengths) + G["max_completion"] <= actor.config.text_config.max_position_embeddings
    dump(
        D / "setup.json",
        {
            "trainable": sum(p.numel() for p in w.values()),
            "prompt_tokens": np.percentile(lengths, [0, 50, 95, 100]).tolist(),
            "parameters": plan["policy"],
            "reward": "PRISM GRPG M64 r1 h1",
            "precision": "BF16, FP32 LoRA",
            "quantized": False,
            "schedule_steps": 120,
            "stop_step": STOP,
            "group": 8,
        },
    )
    score = scorer()
    progress("ready", completed=step, prompt_max=max(lengths), peak=mem(), fast=FAST)
    for s in range(step + 1, STOP + 1):
        use_fast = FAST and s >= 2
        if (D / "pause").exists():
            progress("paused", completed=s - 1)
            return
        if shutil.disk_usage(D).free < 1024**3:
            raise OSError("Less than 1 GiB free")
        lr = G["lr"] * min(1.0, s / math.ceil(G["warmup_ratio"] * G["steps"]))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        values = []
        start = time.time()
        batch = groups(s)
        if use_fast:
            prepare_rollouts(actor, prompts, s, batch)
            gc.collect()
            torch.cuda.empty_cache()
        generation_seconds = time.time() - start
        for i, x in enumerate(batch):
            if (D / "pause").exists():
                progress("paused", completed=s - 1, pending_group=i)
                return
            tick = time.time()
            p = prompts[schedule[s - 1][i]]
            progress(
                "rollout",
                step=s,
                completed=s - 1,
                group=i + 1,
                groups=len(batch),
                prompt_tokens=len(p),
            )
            z, rewards = cached_group(actor, tok, score, s, i, x, p)
            stats = (
                fast_update(actor, tok, ads, w, z, rewards, len(batch))
                if use_fast
                else update_one(actor, tok, ads, z, rewards, len(batch))
            )
            stats.update(seconds=time.time() - tick, prompt=len(p))
            values.append(stats)
            progress(
                "backward",
                step=s,
                completed=s - 1,
                group=i + 1,
                groups=len(batch),
                peak=mem(),
                **stats,
            )
        norm = float(
            torch.nn.utils.clip_grad_norm_(w.values(), G["max_grad_norm"], error_if_nonfinite=True)
        )
        if norm == 0:
            raise ValueError("Zero gradients")
        opt.step()
        cpu = {k: p.detach().cpu().contiguous() for k, p in w.items()}
        assert all(torch.isfinite(p).all() for p in cpu.values())
        assert any(p.abs().max() > 0 for k, p in cpu.items() if k.endswith(".up"))
        stats = {
            "step": s,
            "lr": lr,
            "grad_norm": norm,
            "prompts": len(batch),
            "groups": values,
            "peak": mem(),
            "version": version,
            "seconds": time.time() - start,
        }
        stats.update(fast=use_fast, parallel_generation_seconds=generation_seconds)
        if s in C["checkpoints"]:
            dest = D / f"step{s:03d}.safetensors"
            save_file(
                cpu,
                dest.with_suffix(".partial"),
                metadata={"version": version, "arm": ARM, "step": str(s)},
            )
            dest.with_suffix(".partial").replace(dest)
        dump(D / "metrics" / f"{s:03d}.json", stats)
        torch.save(
            {"version": version, "step": s, "opt": opt.state_dict(), "adapter": cpu},
            state.with_suffix(".partial"),
        )
        state.with_suffix(".partial").replace(state)
        progress(
            "updated", completed=s, grad_norm=norm, lr=lr, seconds=stats["seconds"], peak=mem()
        )
    verify()


def verify():
    final = load_file(D / "step100.safetensors")
    prev = torch.load(D / "latest.pt", weights_only=True, map_location="cpu")
    assert prev["step"] == STOP and prev["version"] == version and len(final) == 192
    assert all(
        torch.equal(t, prev["adapter"][k]) and torch.isfinite(t).all() for k, t in final.items()
    )
    stats = [read(D / "metrics" / f"{s:03d}.json") for s in range(1, STOP + 1)]
    assert all(
        t["version"] == version and t["step"] == s and t["grad_norm"] > 0
        for s, t in enumerate(stats, 1)
    )
    vals = [x for t in stats for x in t["groups"]]
    assert len(vals) == 1592
    report = {
        "completed": STOP,
        "prompts": len(vals),
        "answers": 8 * len(vals),
        "capped": sum(x["capped"] for x in vals),
        "peak_mib": max(t["peak"] for t in stats),
        "mean_kl": float(np.mean([x["kl"] for x in vals])),
        "zero_variance": sum(x["std"] <= 1e-10 for x in vals),
        "sha": sha(D / "step100.safetensors"),
    }
    dump(D / "verified.json", report)
    progress("complete", **report)


if __name__ == "__main__":
    D.mkdir(parents=True, exist_ok=True)
    with FileLock(str(D / "active.lock"), timeout=0):
        try:
            main()
        except BaseException as exc:
            progress("failed", error=type(exc).__name__)
            raise
