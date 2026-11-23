"""Background class per window using ABSOLUTE microvolt rules (ACNS-style), never patient-relative:
patient-relative thresholds would flag different events in a suppressed patient than in a
continuous one."""

from __future__ import annotations

import numpy as np

from eegtda.config import BackgroundCfg


def suppression_fraction(window: np.ndarray, sfreq: float, cfg: BackgroundCfg) -> float:
    """Fraction of the window in segments below cfg.suppression_threshold_uv lasting at least
    cfg.suppression_min_duration_s."""
    raise NotImplementedError("Stage 2")


def classify_background(window: np.ndarray, sfreq: float, cfg: BackgroundCfg) -> str:
    """One of schemas.BACKGROUND_CLASSES: continuous | discontinuous | burst_suppression | suppressed."""
    raise NotImplementedError("Stage 2")
