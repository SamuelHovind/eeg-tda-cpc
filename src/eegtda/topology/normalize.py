"""Scale normalization. VR diagrams are translation-invariant (mean connectivity is invisible) but
scale-sensitive, so both raw and normalized versions are computed; raw scale is a benchmark."""

from __future__ import annotations

import numpy as np


def median_pairwise_distance(x: np.ndarray) -> float:
    raise NotImplementedError("Stage 7")


def scale_normalize(x: np.ndarray) -> np.ndarray:
    """Divide the cloud by its median pairwise distance (isolates shape from spread)."""
    raise NotImplementedError("Stage 7")
