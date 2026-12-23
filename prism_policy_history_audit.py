"""Paired history-size ablation of the author's P-GenRM judge on PRISM training users."""

import collections
import csv
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import prism_policy_data as data
import prism_policy_pgenrm_original as original
from prism_policy_mipo import CONFIG, ENDPOINT, MODEL, api, digest, read, save, token


def execute(tasks, func, label, workers=12):
    tasks = list(tasks)
    done = {}
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(func, k): k for k in tasks}
        for f in as_completed(futures):
            k = futures[f]
            try:
                done[k] = f.result()
            except (OSError, RuntimeError, AssertionError, ValueError, KeyError, TypeError) as e:
                errors.append((k, type(e).__name__, str(e)))
                print(label, "error", k, str(e), flush=True)
            if len(done) % 20 == 0 or len(done) == len(tasks):
                print(label, len(done), "/", len(tasks), flush=True)
    if errors:
        raise RuntimeError(f"{label} failed {len(errors)} tasks; cached all successful tasks")
    return done


def outcome(d):
    return 1.0 if d > 1e-9 else 0.0 if d < -1e-9 else 0.5


OUT = data.CACHE / "judge_history"
SEED = 20261219
N_USERS = 11
LEVELS = (0, 1, 2, 3, 4, 5, 10, 15, 20)


def question_key(index):
    return " ".join(data.context(index)[-1][1].casefold().split())


def prepare_cases():
    """Split each user's distinct conversations before sampling held-out pairs."""
    grouped = collections.defaultdict(lambda: collections.defaultdict(list))
    seen = {}
    conflicts = set()
    for i, row in enumerate(data.rows):
        chosen, rejected = (row[k]["content"] for k in ("chosen", "rejected"))
        key = (row["user_id"], data.context(i), tuple(sorted((chosen, rejected))))
        if key in seen:
            if data.rows[seen[key]]["chosen"]["content"] != chosen:
                conflicts.add(key)
            continue
        seen[key] = i
    for key, i in seen.items():
        if key not in conflicts:
            row = data.rows[i]
            grouped[row["user_id"]][row["conversation_id"]].append(i)

    rng = random.Random(SEED)
    eligible = []
    for user, conversations in sorted(grouped.items()):
        convs = sorted(conversations)
        if len(convs) < 4:
            continue
        rng.shuffle(convs)
        hist_convs, test_convs = convs[: len(convs) // 2], convs[len(convs) // 2 :]
        test_pool = [i for c in test_convs for i in conversations[c]]
        test_questions = {question_key(i) for i in test_pool}
        history = [
            i for c in hist_convs for i in conversations[c] if question_key(i) not in test_questions
        ]
        if len(history) < 5:
            continue
        rng.shuffle(history)
        target = []
        for c in test_convs:
            candidate = [
                i
                for i in conversations[c]
                if question_key(i) not in {question_key(j) for j in target}
            ]
            if candidate:
                target.append(rng.choice(candidate))
            if len(target) == 2:
                break
        if len(target) != 2:
            continue
        assert {data.rows[i]["conversation_id"] for i in history}.isdisjoint(
            data.rows[i]["conversation_id"] for i in target
        )
        assert {question_key(i) for i in history}.isdisjoint(question_key(i) for i in test_pool)
        eligible.append(
            {
                "user": user,
                "history": history,
                "heldout": target,
                "history_conversations": len(hist_convs),
                "heldout_conversations": len(test_convs),
                "heldout_pool_size": len(test_pool),
            }
        )
    # Keep a fixed cohort capable of the later 10/15/20-pair comparisons.
    eligible = [case for case in eligible if len(case["history"]) >= 20]
    assert len(eligible) >= N_USERS
    cases = rng.sample(eligible, N_USERS)
    for i, case in enumerate(cases):
        case["id"] = i
    return cases, len(eligible)


def history_text(indices):
    if not indices:
        return "[No historical preference pairs available.]"
    parts = []
    for i in indices:
        row = data.rows[i]
        conversation = "\n".join(f"{role.title()}: {text}" for role, text in data.context(i))
        parts.append(
            f"{conversation}\nChosen: {row['chosen']['content']}\nRejected: {row['rejected']['content']}"
        )
    return "\n\n".join(parts)


def cache(key, ref, system, user):
    path = OUT / "scores" / f"{ref}.json"
    if path.exists():
        result = read(path)
        assert result["signature"] == ref
        return result["value"]
    result = api(key, system, user, "score", ref, original.parse_scores)
    result["signature"] = ref
    save(path, result)
    return result["value"]


def main():
    cases, eligible = prepare_cases()
    tasks = {}
    comparisons = {}
    for case in cases:
        uid = case["id"]
        for amount in LEVELS:
            indices = case["history"] if amount == "all" else case["history"][:amount]
            history = history_text(indices)
            for target in case["heldout"]:
                row = data.rows[target]
                conversation = data.question(target)
                chosen, rejected = (row[k]["content"] for k in ("chosen", "rejected"))
                refs = []
                for a, b in [(chosen, rejected), (rejected, chosen)]:
                    system, user = original.messages(history, conversation, a, b)
                    ref = digest([MODEL, ENDPOINT, CONFIG["reasoning"]["score"], system, user])
                    tasks.setdefault(ref, (system, user))
                    refs.append(ref)
                comparisons[uid, amount, target] = refs

    protocol = {
        "seed": SEED,
        "source": original.ORIGINAL["source"],
        "source_blob": original.ORIGINAL["blob"],
        "system": original.SYSTEM,
        "user_template": original.USER,
        "history_levels": list(LEVELS),
        "model": MODEL,
        "endpoint": ENDPOINT,
        "reasoning": CONFIG["reasoning"]["score"],
        "dataset_hash": data.sha(data.src),
        "case_hash": digest(cases),
        "eligible_users": eligible,
        "users": N_USERS,
        "target_pairs": 2 * N_USERS,
        "unique_requests": len(tasks),
        "split": "within-user half by distinct conversation; normalized target questions excluded from history",
        "sample": "two strict, deduplicated labeled pairs from different held-out conversations per user with at least 20 history pairs",
        "history": "nested seeded random prefix of fixed history pool",
        "outcome": "both orders; average order outcomes and classify disagreement as tie; ties count 0.5",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "protocol.json").exists():
        assert read(OUT / "protocol.json") == protocol
        assert read(OUT / "cases.json") == cases
    else:
        save(OUT / "protocol.json", protocol)
        save(OUT / "cases.json", cases)
    counts = [len(c["history"]) for c in cases]
    print(
        "Prepared",
        N_USERS,
        "users from",
        eligible,
        "eligible users;",
        2 * N_USERS,
        "held-out pairs;",
        "history min/mean/max",
        min(counts),
        round(float(np.mean(counts)), 2),
        max(counts),
        "unique requests",
        len(tasks),
        flush=True,
    )
    if "--online" not in sys.argv:
        return

    key = token()
    order = list(tasks)
    random.Random(SEED + 1).shuffle(order)
    # Reuse any successful calls from an interrupted run.
    scores = execute(
        order, lambda ref: cache(key, ref, *tasks[ref]), "P-GenRM original", workers=16
    )
    individual = []
    values = np.empty((N_USERS, len(LEVELS), 2))
    for case in cases:
        i = case["id"]
        for j, amount in enumerate(LEVELS):
            for k, target in enumerate(case["heldout"]):
                fwd, rev = [scores[r] for r in comparisons[i, amount, target]]
                directions = [outcome(fwd["A"] - fwd["B"]), outcome(rev["B"] - rev["A"])]
                result = outcome(np.mean(directions) - 0.5)
                values[i, j, k] = result
                individual.append(
                    {
                        "id": i,
                        "level": amount,
                        "target": target,
                        "directions": directions,
                        "outcome": result,
                        "scores": [{"A": fwd["A"], "B": fwd["B"]}, {"A": rev["A"], "B": rev["B"]}],
                    }
                )
    rng = np.random.default_rng(SEED)
    draws = rng.integers(N_USERS, size=(20000, N_USERS))
    means = values.mean(2)
    results = []
    for j, amount in enumerate(LEVELS):
        v = values[:, j, :].ravel()
        delta = means[:, j] - means[:, 0]
        row = {
            "history": amount,
            "users": N_USERS,
            "pairs": len(v),
            "win": int(sum(v == 1)),
            "tie": int(sum(v == 0.5)),
            "loss": int(sum(v == 0)),
            "accuracy": float(v.mean()),
            "ci95": np.quantile(means[:, j][draws].mean(1), [0.025, 0.975]).tolist(),
            "delta": float(delta.mean()),
            "delta_ci95": np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist(),
        }
        results.append(row)
    usage = {
        k: sum((read(f).get("usage") or {}).get(k, 0) or 0 for f in (OUT / "scores").glob("*.json"))
        for k in ("input_tokens", "output_tokens")
    }
    save(OUT / "details.json", individual)
    save(
        OUT / "summary.json",
        {"results": results, "history_counts": counts, "requests": len(tasks), "usage": usage},
    )
    with (OUT / "summary.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print("HISTORY_AUDIT_DONE", flush=True)


if __name__ == "__main__":
    main()
