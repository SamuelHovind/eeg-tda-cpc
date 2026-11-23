"""Vectorizations of persistence diagrams on a FIXED grid (locked decisions `landscape_grid`,
`landscape_n_levels`). Betti curves (not single-scale Betti numbers, which are unstable)."""

from __future__ import annotations

import numpy as np


def persistence_landscape(dgm: np.ndarray, grid: np.ndarray, n_levels: int) -> np.ndarray:
    """(n_levels, len(grid)) landscape of one diagram (GUDHI representations.Landscape)."""
    raise NotImplementedError("Stage 7")


def betti_curve(dgm: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """beta_k(eps) = #{bars: birth <= eps < death} on the grid."""
    raise NotImplementedError("Stage 7")
