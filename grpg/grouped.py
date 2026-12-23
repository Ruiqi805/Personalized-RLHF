"""Grouped RPG (GRPG): mixing distribution for a user-level (panel) logistic model.

Use when each user contributes several comparisons and is assumed to keep one
preference vector across them.

Model
-----
User j has m_j comparisons. Record i of user j has a feature vector x_ij in R^d
and a binary outcome y_ij. All records of one user share a single coefficient
beta drawn from G, and are conditionally independent given beta.  For pairwise
preferences written as preferred-minus-rejected differences, y_ij = 1 for every
record and each factor is sigmoid(x_ij^T beta).

G is approximated by M particles with simplex weights inside the ball
||beta||_2 <= r, and fitted by maximizing the user-average marginal log likelihood

    (1/n) sum_j log sum_k w_k prod_i sigmoid(x_ij^T beta_k)^{y_ij}
                                  (1 - sigmoid(x_ij^T beta_k))^{1 - y_ij}.

The product runs over a user's records before mixing over particles.

Algorithm
---------
1. Solve for the weights at the initial particle locations.
2. Hold the weights fixed and take up to H projected location steps, moving all
   particles together. The direction for particle k is the gradient of the
   objective divided by w_k, so particles with zero weight still move.
3. Re-solve the weights at the new locations. Repeat steps 2-3 for at most T
   blocks, with the inner and outer stopping rules described in ``fit_grpg``.

Data layout
-----------
Arrays are padded per user: x has shape (n_users, m_max, d), y and mask have
shape (n_users, m_max). mask[j, i] = 1 marks a real record; padded slots must
have mask 0 and are ignored. Use ``grpg.pack_users`` to build them from
flat arrays.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logsumexp

from ._common import _nll_is_stable, project_to_ball

GRPG_DEFAULTS = {
    "n_particles": 64,
    "step_size": 0.01,
    "n_blocks": 10,
    "block_length": 1000,
    "early_stopping": True,
    "relative_nll_tolerance": 1e-7,
    "consecutive_corrections": 5,
    "nll_increase_tolerance": 1e-10,
    "inner_stopping": True,
    "inner_check_interval": 20,
    "inner_relative_nll_tolerance": 1e-8,
    "inner_consecutive_checks": 5,
    "inner_nll_increase_tolerance": 1e-10,
    "weight_ftol": 1e-12,
    "weight_max_iterations": 1000,
    "weight_feasibility_tolerance": 1e-10,
    "weight_kkt_tolerance": 1e-5,
    "weight_kkt_strict": False,
}


@dataclass
class GRPGResult:
    """Fitted mixing distribution sum_k weights[k] * delta(particles[k]).

    ``nll_history[t]`` is the user-average negative log marginal likelihood after
    weight solve t (the initial solve is t = 0). ``converged`` means only that the
    outer NLL rule was met; it is not a certificate of global optimality.
    """

    particles: np.ndarray
    weights: np.ndarray
    radius: float
    initial_nll: float
    nll_history: np.ndarray
    weight_kkt_history: np.ndarray
    weight_solver_success: np.ndarray
    weight_solver_iterations: np.ndarray
    block_update_counts: np.ndarray
    block_stop_reasons: tuple
    support_updates: int
    converged: bool
    stop_reason: str
    final_relative_nll_change: float

    @property
    def final_nll(self):
        return float(self.nll_history[-1])


# ---------------------------------------------------------------------------
# Likelihood pieces
# ---------------------------------------------------------------------------


def user_log_components(x, y, mask, particles):
    """Logits (n, m, M) and per-user log likelihood under each particle (n, M)."""
    n, m, d = x.shape
    logits = (x.reshape(n * m, d) @ particles.T).reshape(n, m, len(particles))
    if not np.all(np.isfinite(logits)):
        raise FloatingPointError("Nonfinite logits; check the scale of x and the radius")
    signs = 2 * y[:, :, None] - 1
    log_components = (mask[:, :, None] * log_expit(signs * logits)).sum(axis=1)
    return logits, log_components


def mixture_log_likelihood(log_components, weights):
    """Per-user log sum_k w_k exp(log_components[:, k])."""
    weights = np.asarray(weights, dtype=float)
    if np.any(weights < 0) or not np.all(np.isfinite(weights)) or weights.sum() <= 0:
        raise FloatingPointError("Invalid mixture weights")
    log_weights = np.full(weights.shape, -np.inf)
    np.log(weights, out=log_weights, where=weights > 0)
    result = logsumexp(log_components + log_weights[None, :], axis=1)
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("Nonfinite log marginal likelihood")
    return result


def _weight_objective(log_components, weights):
    """User-average NLL and its gradient in the weights."""
    log_mixture = mixture_log_likelihood(log_components, weights)
    with np.errstate(over="raise", invalid="raise"):
        ratios = np.exp(log_components - log_mixture[:, None])
        gradient = -np.mean(ratios, axis=0)
    return float(-np.mean(log_mixture)), gradient


def location_direction(x, y, mask, logits, log_components, log_mixture):
    """RPG direction for every particle, shape (M, d).

    direction_k = (1/n) sum_j [L_j(beta_k) / sum_l w_l L_j(beta_l)]
                  * sum_i mask_ij (y_ij - sigmoid(x_ij^T beta_k)) x_ij,
    which is the gradient of the objective in beta_k divided by w_k.
    """
    signs = 2 * y[:, :, None] - 1
    residual = mask[:, :, None] * signs * expit(-signs * logits)  # = y - sigmoid(logit)
    with np.errstate(over="raise", invalid="raise"):
        ratios = np.exp(log_components - log_mixture[:, None])
        weighted = residual * ratios[:, None, :]
        n, m, d = x.shape
        direction = weighted.reshape(n * m, -1).T @ x.reshape(n * m, d) / n
    if not np.all(np.isfinite(direction)):
        raise FloatingPointError("Nonfinite location direction; try a smaller step size")
    return direction


def solve_weights(log_components, initial_weights, settings):
    """Maximize the marginal likelihood over the simplex at fixed particles.

    The problem is convex. It is solved with SLSQP from ``initial_weights``.
    Returns (weights, nll, kkt_gap, solver_success, solver_iterations). The KKT
    gap max_k g_k - w^T g (g = gradient of the log likelihood) is reported; it
    only raises an error when ``weight_kkt_strict`` is True.
    """
    # Subtracting a per-user constant does not change the optimal weights.
    offsets = log_components.max(axis=1)
    shifted = log_components - offsets[:, None]
    count = len(initial_weights)
    solved = minimize(
        lambda w: _weight_objective(shifted, w),
        initial_weights,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * count,
        constraints=[
            {"type": "eq", "fun": lambda w: float(w.sum() - 1), "jac": lambda w: np.ones_like(w)}
        ],
        options={
            "ftol": settings["weight_ftol"],
            "maxiter": settings["weight_max_iterations"],
            "disp": False,
        },
    )
    raw = np.asarray(solved.x, dtype=float)
    tolerance = settings["weight_feasibility_tolerance"]
    if (
        not np.all(np.isfinite(raw))
        or abs(float(raw.sum()) - 1) > tolerance
        or float(raw.min()) < -tolerance
        or raw.sum() <= 0
    ):
        raise RuntimeError(f"Weight solve returned an infeasible point: {solved.message}")
    weights = np.maximum(raw, 0)
    weights /= weights.sum()
    objective, negative_gradient = _weight_objective(shifted, weights)
    gradient = -negative_gradient
    gap = max(0.0, float(gradient.max() - weights @ gradient))
    if not np.isfinite(gap):
        raise FloatingPointError("Nonfinite weight KKT gap")
    if settings["weight_kkt_strict"] and gap > settings["weight_kkt_tolerance"]:
        raise RuntimeError(f"Weight KKT gap {gap} exceeds {settings['weight_kkt_tolerance']}")
    return (weights, objective - float(offsets.mean()), gap, bool(solved.success), int(solved.nit))


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def _check_data(x, y, mask):
    x = np.asarray(x, dtype=float)
    if x.ndim != 3 or min(x.shape) == 0:
        raise ValueError("x must have shape (n_users, m_max, d)")
    y = np.ones(x.shape[:2]) if y is None else np.asarray(y, dtype=float)
    mask = np.ones(x.shape[:2]) if mask is None else np.asarray(mask, dtype=float)
    if y.shape != x.shape[:2] or mask.shape != x.shape[:2]:
        raise ValueError("y and mask must have shape (n_users, m_max)")
    if not np.all(np.isfinite(x)) or not np.all((y == 0) | (y == 1)):
        raise ValueError("x must be finite and y must be 0/1")
    if not np.all((mask == 0) | (mask == 1)) or np.any(mask.sum(axis=1) == 0):
        raise ValueError("mask must be 0/1 with at least one real record per user")
    return x, y, mask


def fit_grpg(x, y=None, mask=None, *, radius, initial_particles, initial_weights=None, **settings):
    """Fit Grouped RPG at a fixed radius from given initial particles.

    Parameters
    ----------
    x : array (n_users, m_max, d)
    y : array (n_users, m_max) of 0/1, optional. Defaults to all ones
        (preferred-minus-rejected feature differences).
    mask : array (n_users, m_max) of 0/1, optional. Defaults to all ones.
    radius : float, radius r of the parameter ball.
    initial_particles : array (M, d), every row inside the ball.
    initial_weights : array (M,), optional. Defaults to uniform; it only
        warm-starts the first weight solve.
    **settings : overrides of ``GRPG_DEFAULTS``.

    Stopping rules
    --------------
    Outer: after each block and weight solve, the block qualifies if the relative
    NLL change is <= relative_nll_tolerance and the NLL increase is
    <= nll_increase_tolerance. ``consecutive_corrections`` qualifying blocks in a
    row stop the fit. Otherwise it stops after ``n_blocks`` blocks.
    Inner: every ``inner_check_interval`` location steps, compare the NLL with
    the previous check under the same weights; ``inner_consecutive_checks``
    qualifying checks in a row end the block early. A block never exceeds
    ``block_length`` steps.
    """
    unknown = set(settings) - set(GRPG_DEFAULTS)
    if unknown:
        raise TypeError(f"Unknown settings: {sorted(unknown)}")
    cfg = {**GRPG_DEFAULTS, **settings}
    x, y, mask = _check_data(x, y, mask)
    if not (np.isfinite(radius) and radius > 0):
        raise ValueError("radius must be positive and finite")
    particles = np.asarray(initial_particles, dtype=float).copy()
    if particles.shape != (cfg["n_particles"], x.shape[2]):
        raise ValueError(f"initial_particles must have shape ({cfg['n_particles']}, {x.shape[2]})")
    if not np.all(np.isfinite(particles)) or np.any(np.linalg.norm(particles, axis=1) > radius):
        raise ValueError("initial_particles must be finite and inside the ball")
    if initial_weights is None:
        weights = np.full(cfg["n_particles"], 1.0 / cfg["n_particles"])
    else:
        weights = np.asarray(initial_weights, dtype=float)
        if (
            weights.shape != (cfg["n_particles"],)
            or not np.all(np.isfinite(weights))
            or np.any(weights < 0)
            or weights.sum() <= 0
        ):
            raise ValueError("initial_weights must be finite, nonnegative, with positive sum")
        weights = weights / weights.sum()

    logits, log_components = user_log_components(x, y, mask, particles)
    initial_nll = float(-mixture_log_likelihood(log_components, weights).mean())
    nll_history, kkt_history, solver_success, solver_iterations = [], [], [], []
    block_counts, block_reasons = [], []
    streak = updates = 0
    final_relative_change = np.inf
    stop_reason = "max_blocks"

    for block in range(cfg["n_blocks"] + 1):
        weights, nll, gap, success, iterations = solve_weights(log_components, weights, cfg)
        log_mixture = mixture_log_likelihood(log_components, weights)
        nll_history.append(nll)
        kkt_history.append(gap)
        solver_success.append(success)
        solver_iterations.append(iterations)
        if block > 0:
            stable, final_relative_change = _nll_is_stable(
                nll_history[-2],
                nll_history[-1],
                cfg["relative_nll_tolerance"],
                cfg["nll_increase_tolerance"],
            )
            streak = streak + 1 if stable else 0
            if cfg["early_stopping"] and streak >= cfg["consecutive_corrections"]:
                stop_reason = "relative_nll"
                break
        if block == cfg["n_blocks"]:
            break

        previous_inner_nll = nll
        inner_streak = block_updates = 0
        block_reason = "max_length"
        for _ in range(cfg["block_length"]):
            direction = location_direction(x, y, mask, logits, log_components, log_mixture)
            candidate = particles + cfg["step_size"] * direction
            if not np.all(np.isfinite(candidate)):
                raise FloatingPointError("Nonfinite particle update; try a smaller step size")
            particles = project_to_ball(candidate, radius)
            logits, log_components = user_log_components(x, y, mask, particles)
            log_mixture = mixture_log_likelihood(log_components, weights)
            updates += 1
            block_updates += 1
            if cfg["inner_stopping"] and block_updates % cfg["inner_check_interval"] == 0:
                inner_nll = float(-log_mixture.mean())
                stable, _ = _nll_is_stable(
                    previous_inner_nll,
                    inner_nll,
                    cfg["inner_relative_nll_tolerance"],
                    cfg["inner_nll_increase_tolerance"],
                )
                inner_streak = inner_streak + 1 if stable else 0
                previous_inner_nll = inner_nll
                if inner_streak >= cfg["inner_consecutive_checks"]:
                    block_reason = "inner_stopping"
                    break
        block_counts.append(block_updates)
        block_reasons.append(block_reason)

    return GRPGResult(
        particles=particles,
        weights=weights,
        radius=float(radius),
        initial_nll=initial_nll,
        nll_history=np.asarray(nll_history),
        weight_kkt_history=np.asarray(kkt_history),
        weight_solver_success=np.asarray(solver_success, dtype=bool),
        weight_solver_iterations=np.asarray(solver_iterations, dtype=np.int64),
        block_update_counts=np.asarray(block_counts, dtype=np.int64),
        block_stop_reasons=tuple(block_reasons),
        support_updates=updates,
        converged=stop_reason == "relative_nll",
        stop_reason=stop_reason,
        final_relative_nll_change=float(final_relative_change),
    )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def user_log_likelihood(x, particles, weights, y=None, mask=None):
    """Per-user log marginal likelihood log sum_k w_k prod_i p_ik, shape (n_users,)."""
    x, y, mask = _check_data(x, y, mask)
    _, log_components = user_log_components(x, y, mask, np.asarray(particles, dtype=float))
    return mixture_log_likelihood(log_components, weights)


def choice_probability(x_pairs, particles, weights):
    """Population probability sum_k w_k sigmoid(x^T beta_k) for rows of x_pairs (N, d)."""
    return expit(np.asarray(x_pairs, dtype=float) @ np.asarray(particles).T) @ np.asarray(weights)
