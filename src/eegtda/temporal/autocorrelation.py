"""Classical temporal comparators the recurrence endpoint must be compared with."""

from __future__ import annotations

import numpy as np


def autocorrelation_at_lags(runs: list[np.ndarray], lags_windows: list[int]) -> np.ndarray:
    """Autocorrelation of z_t at the same lags as R_i(lag), pooled within gap-free runs."""
    raise NotImplementedError("Stage 8")


def autocorrelation_time(runs: list[np.ndarray]) -> float:
    raise NotImplementedError("Stage 8")


def step_sizes(runs: list[np.ndarray]) -> np.ndarray:
    """||z_{t+1} - z_t|| distribution (speed of state change)."""
    raise NotImplementedError("Stage 8")


def time_shuffle_check(runs: list[np.ndarray], rng: np.random.Generator) -> float:
    """Sanity test only (recurrence under within-patient shuffling), not an inferential null."""
    raise NotImplementedError("Stage 8")
