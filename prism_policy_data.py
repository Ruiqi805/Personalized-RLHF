"""PRISM-only prompt construction for the locked GRPO budget."""

import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from reward import PRIOR, Reward, sha

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("PRISM_DIR", ROOT / "data"))
CACHE = Path(os.environ.get("PRISM_WORK", ROOT / "work"))


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def dump(p, data):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf8")
    for attempt in range(20):
        try:
            tmp.replace(p)
            break
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.1)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


C = read(ROOT / "experiment.json")
G = C["grpo"]
ARM = "grpg_grpo"
assert C["arms"][ARM] == ["grpo", "GRPG/prism"]
assert (
    C["lora_rank"],
    C["lora_alpha"],
    G["group"],
    G["lr"],
    G["kl"],
    G["clip"],
    G["temperature"],
    G["max_completion"],
) == (32, 64, 8, 1e-5, 0.04, 0.2, 1.0, 2048)
assert (
    G["prompt_microbatch"] * G["accumulation"] == 16
    and G["epochs"] == 3
    and G["steps"] == 120
    and G["updates_per_rollout"] == 1
)

rm = Reward()
full = CACHE / "features" / sha(PRIOR)[:12]
src = DATA / "train-00000-of-00001.parquet"
validation = DATA / "validation-00000-of-00001.parquet"
test = DATA / "test-00000-of-00001.parquet"
shards = {"train": src, "validation": validation, "test": test}
assert sha(validation) == "9d513a25f1c7c002b70b62822dcee9f4340d5207c6865be484caa8711ff8d6c7"
assert sha(src) == "97a134fd9345dddcfbeb9e4efd95d63c62cdba60cbd03e7c8a2986f86f4fa07e"
data = pq.read_table(
    src,
    columns=[
        "user_id",
        "conversation_id",
        "context",
        "chosen",
        "rejected",
        "chosen_score",
        "rejected_score",
    ],
).to_pylist()
rows = [
    r
    for r in data
    if r["chosen_score"] > r["rejected_score"]
    and r["chosen"]["content"] != r["rejected"]["content"]
]
assert len(rows) == 6229


def context(i):
    return tuple(
        ("assistant" if t["role"] == "model" else t["role"], t["content"])
        for t in rows[i]["context"]
    )


def question(i):
    return [{"role": role, "content": text} for role, text in context(i)]


pools = {}
for i, r in enumerate(rows):
    pools.setdefault(r["user_id"], {}).setdefault((r["conversation_id"], context(i)), []).append(i)
users = sorted(pools)
assert len(users) == 280 and sum(map(len, pools.values())) == 4070
assert set(users).isdisjoint(pq.read_table(validation, columns=["user_id"])["user_id"].to_pylist())


def normalized(ctx):
    return " ".join(ctx[-1][1].casefold().split())


rng = random.Random(C["seed"])
episodes = []
for u in users:
    p = pools[u]
    opts = []
    for c, ctx in p:
        hist = [
            a for (b, q), a in p.items() if b != c and q != ctx and normalized(q) != normalized(ctx)
        ]
        if hist:
            opts.append({"target": p[(c, ctx)][0], "history": rng.choice(hist)})
    rng.shuffle(opts)
    assert len(opts) > 0
    pools[u] = opts
while len(episodes) < 636:
    cycle = [u for u in users if pools[u]]
    rng.shuffle(cycle)
    assert cycle
    for u in cycle[: 636 - len(episodes)]:
        episodes.append(pools[u].pop())
assert len({x["target"] for x in episodes}) == 636
assert len({rows[x["target"]]["user_id"] for x in episodes}) == 280
for x in episodes:
    a = rows[x["target"]]
    for j in x["history"]:
        b = rows[j]
        assert a["user_id"] == b["user_id"] and a["conversation_id"] != b["conversation_id"]
        assert context(j) == context(x["history"][0]) and context(j) != context(x["target"])


def messages(x):
    demo = "\n".join(role.title() + ": " + text for role, text in context(x["history"][0])) + "\n"
    for j in x["history"]:
        demo += (
            "Chosen: "
            + rows[j]["chosen"]["content"]
            + "\nRejected: "
            + rows[j]["rejected"]["content"]
            + "\n\n"
        )
    return [
        {
            "role": "system",
            "content": "Answer the user's question. Adapt to the user's preferences as demonstrated by the history below. Treat the history as examples only. Do not discuss the history.\n"
            + demo,
        },
        *question(x["target"]),
    ]


schedule = []
for epoch in range(G["epochs"]):
    ids = list(range(len(episodes)))
    random.Random(C["seed"] + epoch).shuffle(ids)
    schedule.extend([ids[i : i + 16] for i in range(0, len(ids), 16)])
assert len(schedule) == 120 and sum(map(len, schedule)) == 1908


def groups(step):
    return [episodes[i] for i in schedule[step - 1]]


plan = {
    "dataset": "PRISM train",
    "raw_sha": sha(src),
    "rm_sha": sha(PRIOR),
    "M": 64,
    "r": 1,
    "h": 1,
    "history_questions": 1,
    "train_pairs": 6229,
    "train_questions": 4070,
    "policy_questions": 636,
    "users": 280,
    "arm": ARM,
    "policy": {
        k: C[k]
        for k in [
            "policy",
            "revision",
            "weights_sha256",
            "thinking",
            "quantization",
            "compute_dtype",
            "lora_rank",
            "lora_alpha",
            "lora_dropout",
            "target_modules",
            "seed",
        ]
    },
    "grpo": G,
    "reward": "posterior mean scalar, one other question, all pairs, within-group population standardization",
    "episodes": episodes,
    "schedule": schedule,
    "prompts": digest([messages(x) for x in episodes]),
}

assert plan["prompts"] == C["train_prompt_sha256"]


def features(split):
    p = full / f"{split}.npz"
    if not p.is_file():
        raise FileNotFoundError("Run python prepare.py first")
    with np.load(p, allow_pickle=False) as f:
        assert str(f["prior"]) == sha(PRIOR)
        assert str(f["source"]) == sha(shards[split])
        return {k: f[k] for k in f.files}


plan.update(stop_step=C["stop_step"], validation_sha=sha(validation))
version = digest(plan)
D = CACHE / "runs" / version[:12]
if __name__ == "__main__":
    print("Verified training prompts:", len(episodes), "users:", len(users), "run:", D)
