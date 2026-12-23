"""Rebuild local pair features from the two PRISM shards."""

import argparse
import hashlib
import json

import encoder
import numpy as np
import torch
from policy import BASE
from prism_policy_data import PRIOR, C, full, pq, rm, rows, sha, shards


def inputs(split):
    if split == "test":
        assert (
            sha(shards[split]) == "dfc781f2471292335d4c6d12603692e8b71d0455d5170174904e6ede2b7854a6"
        )
    records = (
        rows
        if split == "train"
        else pq.read_table(shards[split], columns=list(rows[0])).to_pylist()
    )
    texts, seen, meta = {}, set(), []
    for row in records:
        if (
            row["chosen_score"] <= row["rejected_score"]
            or row["chosen"]["content"] == row["rejected"]["content"]
        ):
            continue
        ctx = tuple(
            ("assistant" if t["role"] == "model" else t["role"], t["content"])
            for t in row["context"]
        )
        a, b = [
            texts.setdefault((ctx, row[k]["content"]), len(texts)) for k in ("chosen", "rejected")
        ]
        u, c = row["user_id"], row["conversation_id"]
        key = (u, c, min(a, b), max(a, b))
        if split != "train" and key in seen:
            continue
        seen.add(key)
        digest = hashlib.sha256(json.dumps(ctx, ensure_ascii=False).encode()).hexdigest()
        meta.append((u, c, digest, a, b))
    assert len(meta) == {"train": 6229, "validation": 1461, "test": 8540}[split]
    return list(texts), tuple(map(np.array, zip(*meta)))


def save(split, meta, hidden):
    user, conv, ctx, a, b = meta
    phi = rm.project(hidden.cpu().double().numpy())
    x = phi[a] - phi[b]
    assert x.shape == (len(user), 32) and np.isfinite(x).all()
    full.mkdir(parents=True, exist_ok=True)
    temp = full / f"{split}.partial.npz"
    np.savez_compressed(
        temp,
        user=user,
        conv=conv,
        ctx=ctx,
        x=x,
        prior=sha(PRIOR),
        source=sha(shards[split]),
    )
    temp.replace(full / f"{split}.npz")


@torch.inference_mode()
def extract(model, tok, texts):
    tokens = encoder.encode(tok, texts)
    order = sorted(range(len(tokens)), key=lambda i: -len(tokens[i]))
    hidden = torch.empty(len(order), 1024)
    for start in range(0, len(order), 128):
        ids = order[start : start + 128]
        hidden[ids] = encoder.features_for(model.last_token_hidden, tokens, ids, 6144).cpu()
        print(f"Encoded {start + len(ids)}/{len(order)}", flush=True)
    return hidden


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()
    assert sha(next(BASE.glob("*.safetensors"))) == C["weights_sha256"]
    torch.set_num_threads(4)
    model, tok = encoder.load_frozen_map(rm)
    for split in ["train", "validation", "test"] if args.include_test else ["train", "validation"]:
        texts, meta = inputs(split)
        save(split, meta, extract(model, tok, texts))
