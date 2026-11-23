"""Covariance-matched Gaussian null: SENSITIVITY ANALYSIS ONLY.

It does not isolate 'structure beyond second-order statistics': bounded/skewed edge estimates,
uneven occupancy, serial dependence and background-dependent noise all produce excess over a
Gaussian without any topological structure. Pipeline validity rests on surrogates + simulation.
"""

from __future__ import annotations

import numpy as np


def gaussian_null_clouds(z: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """(n_draws, n_points, n_dims) clouds with the same mean and covariance as z."""
    mean = z.mean(axis=0)
    cov = np.cov(z, rowvar=False)
    return rng.multivariate_normal(mean, cov, size=(n_draws, z.shape[0]), method="svd")


def excess_over_null(real_curve: np.ndarray, null_curves: np.ndarray) -> np.ndarray:
    """real minus null mean (curves on a shared grid)."""
    return real_curve - null_curves.mean(axis=0)
