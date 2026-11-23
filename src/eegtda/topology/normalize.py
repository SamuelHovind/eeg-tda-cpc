"""Scale normalization. VR diagrams are translation-invariant (mean connectivity is invisible) but
scale-sensitive, so both raw and normalized versions are computed; raw scale is a benchmark."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist


def median_pairwise_distance(x: np.ndarray) -> float:
    """Median Euclidean distance over all point pairs of an (n, d) cloud."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("Need an (n, d) cloud with at least two points")
    return float(np.median(pdist(x)))


def scale_normalize(x: np.ndarray) -> np.ndarray:
    """Divide the cloud by its median pairwise distance (isolates shape from spread).

    A cloud whose points all coincide has no scale and is rejected rather than divided by zero.
    """
    s = median_pairwise_distance(x)
    if not s > 0:
        raise ValueError("Degenerate cloud: median pairwise distance is zero")
    return np.asarray(x, dtype=float) / s
