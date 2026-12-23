"""One-pair P-GenRM prompt on the existing PRISM validation pilot, excluding step 78."""

import csv
import json
import math
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np
import pyarrow.parquet as pq
from prism_policy_data import validation
from prism_policy_mipo import CONFIG, ENDPOINT, MODEL, PILOT, digest, read, save, token
from prism_policy_pgenrm_original import SYSTEM, USER, messages, parse_scores

src = PILOT
out = src / "pgenrm_onepair_no78"
steps = [0, 1, 3, 5, 10, 20, 25, 40, 60, 80, 100]
limit = 424
lock = threading.Lock()
assert ENDPOINT == "https://dashscope.aliyuncs.com/compatible-mode/v1/responses"
audit = {"reasoning": CONFIG["reasoning"]["score"]}
cases = read(src / "cases.json")
cfg = read(src / "config.json")
assert [s for s in cfg["checkpoints"] if s != 78] == steps
assert digest(cases) == cfg["case_hash"]
answers = {s: read(src / f"answers_{s:03}.json") for s in steps}
for batch in [cases, *answers.values()]:
    assert [x["id"] for x in batch] == list(range(20))
raw = pq.read_table(
    validation,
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
seen = set()
rows = []
for r in raw:
    a, b = [r[k]["content"] for k in ("chosen", "rejected")]
    if a == b or r["chosen_score"] <= r["rejected_score"]:
        continue
    ctx = tuple(
        ("assistant" if t["role"] == "model" else t["role"], t["content"]) for t in r["context"]
    )
    key = (r["user_id"], r["conversation_id"], ctx, tuple(sorted((a, b))))
    if key in seen:
        continue
    seen.add(key)
    rows.append((r, ctx))
assert len(rows) == 1461
tasks, links, selected = {}, {}, []
for i, c in enumerate(cases):
    j = c["history"][0]
    selected.append(j)
    r, ctx = rows[j]
    history = "\n".join(role.title() + ": " + txt for role, txt in ctx)
    history += "\nChosen: " + r["chosen"]["content"] + "\nRejected: " + r["rejected"]["content"]
    assert c["messages"][0]["content"].split("\n", 1)[1].startswith(history + "\n")
    target = tuple(map(tuple, c["context"]))
    assert any(
        t == target
        and q["user_id"] == r["user_id"]
        and q["conversation_id"] != r["conversation_id"]
        for q, t in rows
    )
    assert " ".join(ctx[-1][1].casefold().split()) != " ".join(target[-1][1].casefold().split())
    base = answers[0][i]["answer"]
    for s in steps[1:]:
        policy = answers[s][i]["answer"]
        refs = []
        if base != policy:
            for a, b in [(base, policy), (policy, base)]:
                system, user = messages(history, c["messages"][1:], a, b)
                ref = digest([MODEL, ENDPOINT, audit["reasoning"], system, user])
                tasks[ref] = (system, user)
                refs.append(ref)
        links[s, i] = refs
assert len({rows[j][0]["user_id"] for j in selected}) == 20
assert len(tasks) <= limit
protocol = {
    "steps": steps,
    "model": MODEL,
    "endpoint": ENDPOINT,
    "reasoning": audit["reasoning"],
    "prompt_hash": digest([SYSTEM, USER]),
    "cases": digest(cases),
    "answers": {s: digest(v) for s, v in answers.items()},
    "selection": "first labeled pair in frozen demonstration per user",
    "indices": selected,
    "orders": ["base first", "policy first"],
    "same_answer": "tie",
    "opposite_winners": "tie",
    "tie_credit": 0.5,
    "unique_requests": len(tasks),
    "request_hash": digest(sorted(tasks)),
    "cap": limit,
}
log = out / "attempts.log"


def count():
    return len(log.read_text().splitlines()) if log.exists() else 0


def cache(ref):
    return out / "scores" / (ref + ".json")


print(
    "Validated",
    len(cases),
    "users",
    len(links),
    "comparisons",
    sum(not v for v in links.values()),
    "identical",
    len(tasks),
    "unique requests",
    count(),
    "attempts",
    flush=True,
)
if (out / "protocol.json").exists():
    assert read(out / "protocol.json") == json.loads(json.dumps(protocol))


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def call(ref, key):
    system, user = tasks[ref]
    body = {
        "model": MODEL,
        "input": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "reasoning": {"effort": audit["reasoning"]},
        "store": False,
        "max_output_tokens": 4096,
    }
    req = Request(
        ENDPOINT,
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    with lock:
        if count() >= limit:
            return "budget"
        with log.open("a") as f:
            print(ref, file=f)
    try:
        with build_opener(NoRedirect).open(req, timeout=180) as resp:
            result = json.load(resp)
        if result["status"] != "completed" or not result["model"].startswith(MODEL):
            return "incomplete"
        raw = "".join(
            p["text"]
            for m in result["output"]
            if m.get("type") == "message"
            for p in m["content"]
            if p.get("type") == "output_text"
        ).strip()
        value = parse_scores(raw)
        save(
            cache(ref),
            {
                "ref": ref,
                "A": value["A"],
                "B": value["B"],
                "model": result["model"],
                "usage": result.get("usage"),
            },
        )
        return "ok"
    except HTTPError as e:
        return "HTTP " + str(e.code)
    except (OSError, ValueError, KeyError, TypeError) as e:
        return type(e).__name__


def missing():
    return [r for r in tasks if not cache(r).exists()]


def online():
    key = token()
    save(out / "protocol.json", protocol)
    queue = missing()
    random.Random(1709).shuffle(queue)
    if queue and len(queue) == len(tasks):
        status = call(queue[0], key)
        print("First request:", status, flush=True)
        if status != "ok":
            raise SystemExit(1)
        queue.pop(0)
    for run in range(3):
        if not queue or count() >= limit:
            break
        with ThreadPoolExecutor(max_workers=10) as pool:
            pending = [pool.submit(call, r, key) for r in queue]
            for i, f in enumerate(as_completed(pending), 1):
                status = f.result()
                if status != "ok":
                    print("Issue", status, flush=True)
                if i % 20 == 0 or i == len(queue):
                    print("Completed", i, "/", len(queue), "round", run + 1, flush=True)
                if status in ("HTTP 401", "HTTP 403", "HTTP 402", "HTTP 400"):
                    for x in pending:
                        x.cancel()
                    raise SystemExit(1)
        queue = missing()
        if queue:
            time.sleep(5)
    print(count(), "attempts, missing", len(missing()), flush=True)


def outcome(d):
    return 1 if d > 1e-9 else 0 if d < -1e-9 else 0.5


def report():
    rng = np.random.default_rng(42)
    idx = rng.integers(20, size=(20000, 20))
    results = []
    details = []
    for s in steps[1:]:
        vals = []
        opposite = 0
        same = 0
        for i in range(20):
            refs = links[s, i]
            if refs:
                a, b = [read(cache(ref)) for ref in refs]
                assert [a["ref"], b["ref"]] == refs
                votes = [outcome(a["B"] - a["A"]), outcome(b["A"] - b["B"])]
                opposite += abs(votes[0] - votes[1]) == 1
            else:
                votes = [0.5, 0.5]
                same += 1
            v = outcome(sum(votes) - 1)
            vals.append(v)
            details.append({"step": s, "id": i, "refs": refs, "votes": votes, "result": v})
        lo, hi = np.quantile(np.array(vals)[idx].mean(axis=1), [0.025, 0.975])
        w, l = vals.count(1), vals.count(0)
        p = min(1, 2 * sum(math.comb(w + l, k) for k in range(min(w, l) + 1)) / 2 ** (w + l))
        results.append(
            {
                "step": s,
                "win": w,
                "tie": vals.count(0.5),
                "loss": l,
                "rate": sum(vals) / 20,
                "lo": float(lo),
                "hi": float(hi),
                "opposite": opposite,
                "identical": same,
                "sign_p": p,
            }
        )
    save(out / "details.json", details)
    save(out / "summary.json", {"requests": count(), "unique": len(tasks), "results": results})
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print((out / "summary.csv").read_text())


if __name__ == "__main__":
    if "--online" in sys.argv and missing():
        online()
    if "--report" in sys.argv:
        assert not missing()
        report()
