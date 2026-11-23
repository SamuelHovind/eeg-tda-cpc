"""Patient clouds: same number of windows per patient, spread over clock-time bins.

Why: total persistence scales with point count, and coverage is outcome-linked (recordings end at
awakening/death/WLST), so equal windows with unequal clock-time sampling would confound outcome.
The patient is always the unit of inference: summaries are averaged over repeated subsamples.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eegtda.config import Config


def meets_min_coverage(window_table: pd.DataFrame, rule: object) -> bool:
    """Apply the locked `min_coverage_rule`. Failures are excluded and counted by CPC (reporting)."""
    raise NotImplementedError("Stage 6")


def sample_cloud(
    window_table: pd.DataFrame, rng: np.random.Generator, n_bins: int, cloud_size: int
) -> np.ndarray:
    """Indices of `cloud_size` valid windows, equal per clock-time bin, without replacement."""
    raise NotImplementedError("Stage 6")


def draw_subsamples(cfg: Config, patient_id: str) -> np.ndarray:
    """(n_subsamples, cloud_size) index array. Uses utils.seeds.make_rng(seed, patient_id, "subsample", k)."""
    raise NotImplementedError("Stage 6")


def occupancy_equalized_subsample(z: np.ndarray, rng: np.random.Generator, cloud_size: int) -> np.ndarray:
    """SENSITIVITY variant. Clouds of time-sampled windows weight states by dwell time, so they
    describe the observed repertoire, not the reachable one. Density-balanced / landmark
    subsampling separates 'which states' from 'how long', with outlier protection (plain
    farthest-point sampling latches onto artifacts)."""
    raise NotImplementedError("Stage 6")


def continuous_background_mask(window_table: pd.DataFrame) -> np.ndarray:
    """CONTROL variant: continuous-background windows only. If CPC groups still differ here, the
    result cannot be explained by known malignant patterns."""
    raise NotImplementedError("Stage 6")
