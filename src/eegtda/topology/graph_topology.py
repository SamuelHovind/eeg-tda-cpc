"""Loops of a weighted 19-electrode network: the clique complex over all link ranks.

Links enter one at a time, strongest first; triangles and larger cliques fill in as soon as their links
are there. What is ranked is what is left after one level per electrode is removed (a strong electrode
strengthens all its links) and, if asked, the mean of each quartile of electrode distance.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from ripser import ripser

N = 19
N_EDGES = N * (N - 1) // 2
EDGES = np.stack(np.triu_indices(N, k=1), axis=1)  # (171, 2), the order of every edge vector
# approximate 2-D scalp positions (unit head radius) in schemas.CHANNELS_1020 order
SCALP_XY = np.array(
    [(-0.30, 0.95), (0.30, 0.95), (-0.80, 0.60), (-0.40, 0.50), (0.00, 0.45), (0.40, 0.50),
     (0.80, 0.60), (-1.00, 0.00), (-0.50, 0.00), (0.00, 0.00), (0.50, 0.00), (1.00, 0.00),
     (-0.80, -0.60), (-0.40, -0.50), (0.00, -0.45), (0.40, -0.50), (0.80, -0.60), (-0.30, -0.95),
     (0.30, -0.95)]
)  # fmt: skip
_D = np.linalg.norm(SCALP_XY[EDGES[:, 0]] - SCALP_XY[EDGES[:, 1]], axis=1)
DISTANCE_QUARTILE = np.searchsorted(np.quantile(_D, [0.25, 0.5, 0.75]), _D, side="right")  # 0 = near ... 3 = far
_TIES = np.random.default_rng(20261214).permutation(N_EDGES)


@lru_cache(maxsize=2)
def _design(distance: bool) -> tuple[np.ndarray, np.ndarray]:
    """Design of level_i + level_j [+ distance quartile] over the links, and its pseudo-inverse."""
    x = np.zeros((N_EDGES, N))
    x[np.arange(N_EDGES), EDGES[:, 0]] = x[np.arange(N_EDGES), EDGES[:, 1]] = 1.0
    if distance:  # the first quartile is left out: the levels already span the constant
        x = np.hstack([x, (DISTANCE_QUARTILE[:, None] == np.arange(1, 4)).astype(float)])
    return x, np.linalg.pinv(x)


def residual(z: np.ndarray, distance: bool = False) -> np.ndarray:
    """z minus its least-squares fit by electrode levels (and the distance term)."""
    x, pinv = _design(distance)
    return z - x @ (pinv @ z)


def edge_ranks(z: np.ndarray) -> np.ndarray:
    """1 = strongest. Ties are broken by a fixed pseudo-random order, not by edge index, which would give
    tied links a spatial pattern."""
    if not np.isfinite(z).all():
        raise ValueError("the network has missing values")
    r = np.empty(N_EDGES, dtype=int)
    r[np.lexsort((_TIES, -np.asarray(z)))] = np.arange(1, N_EDGES + 1)
    return r


def loop_bars(ranks: np.ndarray) -> np.ndarray:
    """(n, 2) ranks at which every loop (H1) of the clique complex opens and is filled."""
    d = np.zeros((N, N))
    d[EDGES[:, 0], EDGES[:, 1]] = d[EDGES[:, 1], EDGES[:, 0]] = ranks
    return np.rint(ripser(d, maxdim=1, distance_matrix=True)["dgms"][1]).astype(int).reshape(-1, 2)
