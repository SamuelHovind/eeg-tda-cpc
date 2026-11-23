"""Vectorizations of persistence diagrams on a FIXED grid (locked decisions `landscape_grid`,
`landscape_n_levels`). Betti curves (not single-scale Betti numbers, which are unstable).

Pure numpy, so group statistics do not depend on GUDHI or giotto-tda.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def make_grid(spec: Any) -> np.ndarray:
    """Grid from a locked decision value: {start, stop, n_points} or a 1-d array-like."""
    if isinstance(spec, dict):
        start, stop, n = float(spec["start"]), float(spec["stop"]), int(spec["n_points"])
        if not (stop > start and n >= 2):
            raise ValueError(f"Bad landscape grid {spec!r}")
        return np.linspace(start, stop, n)
    grid = np.asarray(spec, dtype=float)
    if grid.ndim != 1 or grid.size < 2 or np.any(np.diff(grid) <= 0):
        raise ValueError("Grid must be a strictly increasing 1-d array")
    return grid


def _finite_bars(dgm: np.ndarray) -> np.ndarray:
    dgm = np.asarray(dgm, dtype=float).reshape(-1, 2)
    return dgm[np.isfinite(dgm[:, 1])]


def persistence_landscape(dgm: np.ndarray, grid: np.ndarray, n_levels: int) -> np.ndarray:
    """(n_levels, len(grid)) landscape of one diagram.

    lambda_k(t) is the k-th largest value of the tent functions max(0, min(t - b, d - t)) over
    the finite bars (b, d). Infinite bars (the single essential H0 class) are ignored: they
    carry no scale information.
    """
    if n_levels < 1:
        raise ValueError("n_levels must be >= 1")
    grid = np.asarray(grid, dtype=float)
    out = np.zeros((n_levels, grid.size))
    bars = _finite_bars(dgm)
    if bars.size == 0:
        return out
    b, d = bars[:, :1], bars[:, 1:]
    tents = np.maximum(0.0, np.minimum(grid[None, :] - b, d - grid[None, :]))  # (m, G)
    k = min(n_levels, tents.shape[0])
    top = -np.partition(-tents, k - 1, axis=0)[:k]  # k largest per column, unordered
    top = -np.sort(-top, axis=0)  # descending
    out[:k] = top
    return out


def betti_curve(dgm: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """beta_k(eps) = #{bars: birth <= eps < death} on the grid (infinite bars are counted)."""
    grid = np.asarray(grid, dtype=float)
    dgm = np.asarray(dgm, dtype=float).reshape(-1, 2)
    if dgm.size == 0:
        return np.zeros(grid.size)
    b, d = dgm[:, :1], dgm[:, 1:]
    return ((b <= grid[None, :]) & (grid[None, :] < d)).sum(axis=0).astype(float)
