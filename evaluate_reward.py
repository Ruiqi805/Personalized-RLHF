"""PRISM held-out evaluation for M=64, r=1, h=1 with one rotated question."""

import numpy as np
from prism_policy_data import features, rm, users
from scipy.special import expit, log_expit, softmax


def logw(w):
    z = np.full_like(w, -np.inf)
    return np.log(w, out=z, where=w > 0)


fields = ["prob_acc", "scalar_acc", "log_loss"]


def dataset(part):
    z = features(part)
    u, conv, ctx = z["user"], z["conv"], z["ctx"]
    assert set(u).isdisjoint(users)
    if part == "test":
        assert set(u).isdisjoint(features("validation")["user"])
    people = np.unique(u)
    hist = []
    owner = []
    targets = []
    for i, k in enumerate(people):
        rows = np.flatnonzero(u == k)
        c, q = conv[rows], ctx[rows]
        for cc, qq in sorted(set(zip(c, q))):
            s = rows[(c == cc) & (q == qq)]
            t = rows[(c != cc) & (q != qq)]
            if len(t):
                hist.append(s)
                owner.append(i)
                targets.append(t)
    expected = (65, 1461, 976) if part == "validation" else (376, 8540, 5575)
    assert (len(people), len(u), len(hist)) == expected
    counts = np.bincount(owner)
    assert counts.min() > 0 and np.all(np.diff(owner) >= 0)
    si = np.array(list(map(len, hist)))
    ti = np.array(list(map(len, targets)))
    return {
        "x": z["x"],
        "users": people,
        "counts": counts,
        "si": si,
        "ti": ti,
        "s": np.concatenate(hist),
        "t": np.concatenate(targets),
        "pos": np.repeat(np.arange(len(hist)), ti),
        "S": np.r_[0, si.cumsum()[:-1]],
        "T": np.r_[0, ti.cumsum()[:-1]],
        "U": np.r_[0, counts.cumsum()[:-1]],
    }


def outcomes(d, a, w, hs):
    z = d["x"] @ a.T
    ev = np.add.reduceat(log_expit(z)[d["s"]], d["S"], axis=0) / d["si"][:, None]
    scores = expit(z)[d["t"]]
    diffs = z[d["t"]]
    for h in hs:
        scale = d["si"][:, None] if h == "product" else float(h)
        q = softmax(logw(w) + ev * scale, axis=1)[d["pos"]]
        p = np.einsum("ij,ij->i", scores, q)
        v = np.einsum("ij,ij->i", diffs, q)
        assert np.isfinite([p, v]).all()
        y = np.column_stack(
            ((p > 0.5) + 0.5 * (p == 0.5), (v > 0) + 0.5 * (v == 0), -np.log(p.clip(1e-15, 1)))
        )
        per_hist = np.add.reduceat(y, d["T"], axis=0) / d["ti"][:, None]
        yield h, np.add.reduceat(per_hist, d["U"], axis=0) / d["counts"][:, None]


def metrics(y):
    return dict(zip(fields, map(float, y.mean(0))))


if __name__ == "__main__":
    for split in ["validation", "test"]:
        data = dataset(split)
        _, values = next(outcomes(data, rm.atoms, rm.weights, [1.0]))
        print(split, len(values), "users", metrics(values))
