"""Artifact detection. A flagged window is dropped (never interpolated: interpolation fabricates
connectivity). Drop rates are tracked by group and must be reported."""

from __future__ import annotations

import numpy as np
import pandas as pd

from eegtda.config import ArtifactCfg


def detect_artifacts(window: np.ndarray, sfreq: float, cfg: ArtifactCfg) -> list[str]:
    """Return the subset of schemas.ARTIFACT_FLAGS raised for one (n_channels, n_samples) window:
    flatline, extreme amplitude, EMG/high-frequency power, line noise, electrode pops, ECG."""
    raise NotImplementedError("Stage 2")


def drop_rates(window_tables: pd.DataFrame, group_by: list[str]) -> pd.DataFrame:
    """Fraction of windows dropped per flag, by site (and, for reporting only, by CPC)."""
    raise NotImplementedError("Stage 2")
