"""Paired checkpoint pilot on distinct PRISM validation users."""

import gc
import hashlib
import json
import random
import time
from collections import defaultdict

from prism_policy_data import (
    C,
    D,
    G,
    digest,
    dump,
    features,
    np,
    pq,
    read,
    rm,
    sha,
    validation,
    version,
)
from prism_policy_data import users as training_users

OUT = D / "validation_pilot_20"
SEED = 20261218
CAP = G["max_completion"]


def cases():
    source = validation
    feature = features("validation")
    rows = []
    seen = set()
    ids = {}
    for row in pq.read_table(
        source,
        columns=[
            "user_id",
            "conversation_id",
            "context",
            "chosen",
            "rejected",
            "chosen_score",
            "rejected_score",
        ],
    ).to_pylist():
        if (
            row["chosen_score"] <= row["rejected_score"]
            or row["chosen"]["content"] == row["rejected"]["content"]
        ):
            continue
        ctx = tuple(
            ("assistant" if x["role"] == "model" else x["role"], x["content"])
            for x in row["context"]
        )
        a, b = [ids.setdefault((ctx, row[k]["content"]), len(ids)) for k in ("chosen", "rejected")]
        key = (row["user_id"], row["conversation_id"], min(a, b), max(a, b))
        if key in seen:
            continue
        seen.add(key)
        rows.append((row, ctx))
    assert len(rows) == 1461
    np.testing.assert_array_equal([r["user_id"] for r, _ in rows], feature["user"])
    np.testing.assert_array_equal([r["conversation_id"] for r, _ in rows], feature["conv"])
    np.testing.assert_array_equal(
        [hashlib.sha256(json.dumps(c, ensure_ascii=False).encode()).hexdigest() for _, c in rows],
        feature["ctx"],
    )
    users = defaultdict(lambda: defaultdict(list))
    for i, (r, c) in enumerate(rows):
        users[r["user_id"]][(r["conversation_id"], c)].append(i)
    assert len(users) == 65 and set(users).isdisjoint(training_users)
    rng = random.Random(SEED)
    result = []
    for u in rng.sample(sorted(users), 20):
        groups = users[u]
        keys = list(groups)
        choices = [
            (k, h)
            for k in keys
            for h in keys
            if k[0] != h[0]
            and k[1] != h[1]
            and " ".join(k[1][-1][1].casefold().split()) != " ".join(h[1][-1][1].casefold().split())
        ]
        k, h = rng.choice(choices)
        history = groups[h]
        demo = "\n".join(role.title() + ": " + text for role, text in h[1]) + "\n"
        for j in history:
            demo += (
                "Chosen: "
                + rows[j][0]["chosen"]["content"]
                + "\nRejected: "
                + rows[j][0]["rejected"]["content"]
                + "\n\n"
            )
        messages = [
            {
                "role": "system",
                "content": "Answer the user's question. Adapt to the user's preferences as demonstrated by the history below. Treat the history as examples only. Do not discuss the history.\n"
                + demo,
            },
            *[{"role": a, "content": b} for a, b in k[1]],
        ]
        result.append(
            {
                "id": len(result),
                "context": k[1],
                "messages": messages,
                "history": history,
                "posterior": rm.posterior(feature["x"][history]).tolist(),
            }
        )
    return result


def freeze_steps():
    assert read(D / "verified.json")["completed"] == C["stop_step"]
    return C["checkpoints"]


def greedy(runner, prompts, ends):
    import torch

    n = len(prompts)
    runner.id.zero_()
    runner.pos.zero_()
    eos = torch.tensor(ends, device="cuda")
    tokens = torch.empty((CAP, n), dtype=torch.long, device="cuda")
    for i, p in enumerate(prompts):
        assert len(p) + CAP <= runner.limit
        logits = runner.start(p, slice(i, i + 1))
        tokens[0, i] = logits.argmax()
    runner.id[:n, 0] = tokens[0]
    finished = (tokens[0, :, None] == eos).any(1)
    count = 1
    while count < CAP:
        logits = runner.next(runner.id)
        tokens[count] = logits[:n].argmax(-1)
        runner.id[:n, 0] = tokens[count]
        finished.logical_or_((tokens[count, :, None] == eos).any(1))
        runner.pos.clamp_max_(runner.limit - 1)
        count += 1
        if count % 8 == 0 and bool(finished.all()):
            break
    return [
        v[: next((j + 1 for j, x in enumerate(v) if x in ends), len(v))]
        for v in tokens[:count].T.tolist()
    ]


def generate():
    import encoder as enc
    import torch
    from learn import restore
    from policy import load_policy, render
    from prism_replay import Replay
    from safetensors.torch import load_file

    torch.set_num_threads(4)
    steps = freeze_steps()
    rows = cases()
    config = {
        "checkpoints": steps,
        "weights": {str(s): sha(D / f"step{s:03d}.safetensors") for s in steps if s},
        "n": len(rows),
        "seed": SEED,
        "split": "PRISM validation",
        "cap": CAP,
        "decode": "greedy CUDA graph",
        "case_hash": digest(rows),
        "version": version,
    }
    OUT.mkdir(exist_ok=True)
    if (OUT / "config.json").exists():
        assert digest(read(OUT / "config.json")) == digest(config)
    else:
        dump(OUT / "config.json", config)
        dump(OUT / "cases.json", rows)
    actor, tok, ads, w = load_policy("grpg_grpo")
    assert all(torch.count_nonzero(p) == 0 for k, p in w.items() if k.endswith(".up"))
    prompts = [tok.encode(render(tok, r["messages"]), add_special_tokens=False) for r in rows]
    maxlen = max(map(len, prompts))
    limit = max(4096, ((maxlen + CAP + 255) // 256) * 256)
    print(
        "prompts", len(rows), "steps", steps, "max_input", maxlen, "cache_limit", limit, flush=True
    )
    with torch.inference_mode():
        runner = Replay(actor, 20, limit=limit)
        for step in steps:
            f = OUT / f"answers_{step:03d}.json"
            if f.exists():
                continue
            if step:
                restore(w, load_file(D / f"step{step:03d}.safetensors"))
            t = time.time()
            ys = greedy(runner, prompts, actor.generation_config.eos_token_id)
            values = [
                {
                    "id": i,
                    "answer": tok.decode(y, skip_special_tokens=True).strip(),
                    "tokens": len(y),
                    "capped": len(y) == CAP,
                }
                for i, y in enumerate(ys)
            ]
            assert len(values) == len(rows)
            dump(f, values)
            print(
                "generated",
                step,
                "seconds",
                round(time.time() - t, 1),
                "tokens",
                sum(v["tokens"] for v in values),
                "capped",
                sum(v["capped"] for v in values),
                flush=True,
            )
    del runner, actor, w, ads
    gc.collect()
    torch.cuda.empty_cache()
    model, tokenizer = enc.load_frozen_map(rm)
    model.cuda().eval()
    answers = {s: read(OUT / f"answers_{s:03d}.json") for s in steps}
    with torch.inference_mode():
        for i, row in enumerate(rows):
            ctx = tuple(map(tuple, row["context"]))
            batch = enc.encode(tokenizer, [(ctx, answers[s][i]["answer"]) for s in steps])
            order = sorted(range(len(batch)), key=lambda i: -len(batch[i]))
            h = enc.features_for(model.last_token_hidden, batch, order, 6144)
            phi = rm.project(h.cpu().double().numpy()[np.argsort(order)])
            score = rm.utility(phi, np.array(row["posterior"]))
            for s, v in zip(steps, score):
                answers[s][i]["reward"] = float(v)
    for step, values in answers.items():
        dump(OUT / f"answers_{step:03d}.json", values)
    print("LOCAL_DONE", flush=True)


if __name__ == "__main__":
    generate()
