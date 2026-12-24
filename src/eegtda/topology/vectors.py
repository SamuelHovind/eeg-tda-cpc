"""Whole persistence diagrams as fixed-length vectors, for the classification comparison (classify.py)."""

from __future__ import annotations

import numpy as np


def landscapes(b: np.ndarray, grid: np.ndarray, n: int = 3) -> np.ndarray:
    """The first n persistence landscapes of bars (k, 2) on `grid`, one after the other (Bubenik 2015)."""
    out = np.zeros((n, grid.size))
    if len(b):
        tent = np.maximum(np.minimum(grid - b[:, :1], b[:, 1:] - grid), 0)
        top = -np.sort(-tent, axis=0)[:n]
        out[: len(top)] = top
    return out.ravel()


def image(b: np.ndarray, birth: np.ndarray, length: np.ndarray) -> np.ndarray:
    """Persistence image over birth and bar length: Gaussian bumps one pixel wide, weighted by
    length (Adams et al. 2017)."""
    if not len(b):
        return np.zeros(birth.size * length.size)
    x = b[:, 1] - b[:, 0]
    u = np.exp(-(((b[:, :1] - birth) / (birth[1] - birth[0])) ** 2) / 2)
    v = np.exp(-(((x[:, None] - length) / (length[1] - length[0])) ** 2) / 2)
    return np.einsum("k,ki,kj->ij", x, u, v).ravel()
