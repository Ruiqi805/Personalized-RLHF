"""Random particle initialization for grouped RPG."""

import numpy as np


def sample_ball(n_points, dimension, radius, rng):
    """Uniform sample from the d-dimensional ball of the given radius."""
    directions = rng.normal(size=(n_points, dimension))
    norms = np.linalg.norm(directions, axis=1)
    while np.any(norms == 0):
        zero = norms == 0
        directions[zero] = rng.normal(size=(int(zero.sum()), dimension))
        norms[zero] = np.linalg.norm(directions[zero], axis=1)
    radii = radius * rng.random(n_points) ** (1.0 / dimension)
    return directions * (radii / norms)[:, None]


def random_init(n_particles, dimension, radius, seed):
    return sample_ball(n_particles, dimension, radius, np.random.default_rng(seed))
