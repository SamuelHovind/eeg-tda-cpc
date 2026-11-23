"""Recurrence curve R_i(lag) from the SAME pairwise distance matrix used for persistent homology.

The 1-skeleton of the Rips complex is a thresholded recurrence plot: the static analysis uses all
pairs regardless of time; this endpoint uses pairs at fixed lags. One matrix, two questions.
Computed on contiguous valid runs in ORIGINAL time order (not on the shuffled subsamples), and
never across gaps.

Working definition (confirm before pre-registering): for patient i,
    R_i(lag) = fraction of valid pairs (t, t + lag) inside gap-free runs with ||z_t - z_{t+lag}|| <= r_i,
where r_i is a fixed quantile (decision `recurrence_quantile`) of patient i's own pairwise
distances. The 'leave-and-return' variant (secondary) separates dwelling from returning: the state
must exit the r_i-ball and come back.
"""

from __future__ import annotations

import numpy as np


def recurrence_radius(z: np.ndarray, quantile: float) -> float:
    raise NotImplementedError("Stage 8")


def recurrence_at_lag(runs: list[np.ndarray], lag_windows: int, radius: float) -> float:
    """R_i(lag) over a list of (run_length, 171) arrays from windowing.contiguous_runs."""
    raise NotImplementedError("Stage 8")


def leave_and_return(runs: list[np.ndarray], lag_windows: int, radius: float) -> float:
    """Secondary variant: separates dwelling from returning."""
    raise NotImplementedError("Stage 8")


def summarize_recurrence(curve: np.ndarray, lags_min: list[float], scalar: str) -> float:
    """Reduce R_i(lag) to the ONE prespecified scalar (decision `recurrence_summary`)."""
    raise NotImplementedError("Stage 8")
