"""Frozen population prior. User posteriors are computed in memory."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import log_expit, softmax

ROOT = Path(__file__).resolve().parent
DEFAULT_PRIOR = ROOT / "assets/prior.npz"
PRIOR = Path(os.environ.get("PRISM_PRIOR", DEFAULT_PRIOR))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, text):
    if not ok:
        raise ValueError(text)


class Reward:
    def __init__(self):
        if PRIOR.resolve() == DEFAULT_PRIOR.resolve():
            expected = json.loads((ROOT / "experiment.json").read_text())["prior_sha256"]
        else:
            expected = json.loads(PRIOR.with_name("grpg.json").read_text())["sha256"]
        require(sha(PRIOR) == expected, "Prior mismatch")
        with np.load(PRIOR, allow_pickle=False) as d:
            require(set(d.files) == {"projection", "particles", "weights"}, "Unexpected fields")
            self.atoms = d["particles"]
            self.weights = d["weights"]
            self.projection = d["projection"]
        require(
            all(np.isfinite(x).all() for x in (self.atoms, self.projection, self.weights)),
            "Nonfinite parameters",
        )
        require(
            self.atoms.shape == (64, 32)
            and self.weights.shape == (64,)
            and self.projection.shape == (32, 1024),
            "Invalid shape",
        )
        require(max(np.linalg.norm(self.atoms, axis=1)) <= 1 + 1e-9, "Invalid radius")
        require(
            np.min(self.weights) >= 0 and abs(self.weights.sum() - 1) < 1e-10,
            "Invalid probabilities",
        )

    def project(self, hidden):
        return np.asarray(hidden, dtype=float) @ self.projection.T

    def posterior(self, support):
        x = np.atleast_2d(np.asarray(support, dtype=float))
        require(
            x.ndim == 2 and x.shape[1] == 32 and len(x) > 0 and np.isfinite(x).all(),
            "Invalid support question",
        )
        lw = np.full_like(self.weights, -np.inf)
        np.log(self.weights, out=lw, where=self.weights > 0)
        return softmax(lw + log_expit(x @ self.atoms.T).mean(0))

    def utility(self, phi, q):
        return np.asarray(phi) @ (q @ self.atoms)
