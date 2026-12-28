"""Non-overlapping windows of `window_length_s` (60 s) in one recording. They never span two files; a
tail shorter than a window is dropped."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from eegtda.config import Config


def windows_for_minutes(cfg: Config) -> int:
    """Windows in the recording length every patient contributes (study.lock_minutes)."""
    if cfg.analysis_minutes is None:
        raise ValueError("the recording length is not chosen yet: run python -m eegtda.study")
    return int(round(cfg.analysis_minutes * 60 / cfg.windows.length_s))


def make_window_table(
    recording_id: str,
    n_samples: int,
    sfreq: float,
    length_s: float,
    days_from_arrest: float = math.nan,
) -> pd.DataFrame:
    """Complete, non-overlapping windows of ONE recording."""
    length = int(round(length_s * sfreq))
    if length < 1:
        raise ValueError("window must be at least one sample")
    n_win = n_samples // length
    start = np.arange(n_win, dtype=np.int64) * length
    start_s = start / sfreq
    return pd.DataFrame(
        {
            "recording_id": recording_id,
            "window_idx": np.arange(n_win, dtype=np.int64),
            "start_sample": start,
            "n_samples": np.full(n_win, length, dtype=np.int64),
            "start_s": start_s,
            "stop_s": (start + length) / sfreq,
            "days_from_arrest": float(days_from_arrest),
        }
    )
