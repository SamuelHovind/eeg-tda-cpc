"""Patient-level benchmarks. Location and spread are NOT topology and are measured explicitly:
VR is translation-invariant (mean connectivity invisible) and H0 is largely predictable from
spread and effective dimension (R^2 ~ 0.97 in simulation)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from eegtda.config import Config


def background_time_fractions(window_table: pd.DataFrame) -> dict[str, float]:
    """Fraction of valid time per background class (continuous/discontinuous/burst-suppression/suppressed)."""
    raise NotImplementedError("Stage 9")


def spread_trace(z: np.ndarray) -> float:
    """trace of the covariance."""
    raise NotImplementedError("Stage 9")


def participation_ratio(z: np.ndarray) -> float:
    """Effective dimension: (sum lambda)^2 / sum lambda^2 over covariance eigenvalues."""
    raise NotImplementedError("Stage 9")


def mean_nn_distance(z: np.ndarray) -> float:
    raise NotImplementedError("Stage 9")


def raw_h0_summary(z: np.ndarray) -> float:
    """Total H0 persistence = MST weight on the raw cloud."""
    raise NotImplementedError("Stage 9")


def build_patient_benchmarks(cfg: Config, patient_id: str) -> pd.DataFrame:
    """One row: time fractions per background class, suppression ratio, band power, mean dwPLI,
    spread, participation ratio, mean NN distance, raw H0 summary, reliability index,
    autocorrelation time."""
    raise NotImplementedError("Stage 9")
