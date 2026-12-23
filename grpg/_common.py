"""Stopping and projection helpers for grouped RPG."""

import numpy as np


def _nll_is_stable(previous, current, relative_tolerance, increase_tolerance):
    """Stopping test: relative change small and no material increase."""
    change = current - previous
    relative = abs(change) / max(abs(previous), 1e-12)
    stable = (
        np.isfinite(relative) and relative <= relative_tolerance and change <= increase_tolerance
    )
    return bool(stable), float(relative)


def project_to_ball(particles, radius):
    """Project each row onto the ball ||beta||_2 <= radius."""
    norms = np.linalg.norm(particles, axis=1)
    if not np.all(np.isfinite(norms)):
        raise FloatingPointError("Particle norm overflow")
    return particles / np.maximum(1.0, norms / radius)[:, None]
