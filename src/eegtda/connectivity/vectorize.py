"""Connectivity matrix <-> upper-triangle edge vector (z_w in R^171 for 19 channels)."""

from __future__ import annotations

import numpy as np

from eegtda.schemas import N_CHANNELS


def edge_indices(n_channels: int = N_CHANNELS) -> tuple[np.ndarray, np.ndarray]:
    """Row/column indices of the strict upper triangle, in row-major order."""
    return np.triu_indices(n_channels, k=1)


def matrix_to_edges(a: np.ndarray) -> np.ndarray:
    """(C, C) symmetric matrix -> (C*(C-1)/2,) vector."""
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"Expected a square matrix, got shape {a.shape}")
    return a[edge_indices(a.shape[0])]


def edges_to_matrix(z: np.ndarray, n_channels: int = N_CHANNELS, diagonal: float = 0.0) -> np.ndarray:
    """Inverse of matrix_to_edges; returns a symmetric matrix with the given diagonal."""
    iu = edge_indices(n_channels)
    if z.shape != (len(iu[0]),):
        raise ValueError(f"Expected {len(iu[0])} edges for {n_channels} channels, got {z.shape}")
    a = np.full((n_channels, n_channels), diagonal, dtype=z.dtype)
    a[iu] = z
    a[(iu[1], iu[0])] = z
    return a
