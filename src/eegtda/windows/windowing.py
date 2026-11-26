"""Non-overlapping windows at two scales (pipeline v2, docs/pipeline_v2.md).

  * "primary":     decision `window_length_s` (proposed 60 s): topology and benchmarks (Stages 7, 9)
  * "variability": decision `variability_window_s` (proposed 30 s): window-to-window SD (Stage 8)

Windows of one scale never overlap, never span two files and never extend past the end of a
recording; the tail shorter than a window is dropped. (v1's between-window overlap, decision
`window_overlap`, is retired: it gave no gain in the simulations. The overlap that helps is the
sub-epoch overlap INSIDE a window, decision `sub_epoch_design`, see windows/subepochs.py.)
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from eegtda.config import Config

SCALES: tuple[str, ...] = ("primary", "variability")


def window_lengths(cfg: Config) -> dict[str, float]:
    """Window length in seconds per scale, from the decisions."""
    out = {
        "primary": float(cfg.decisions.get("window_length_s")),
        "variability": float(cfg.decisions.get("variability_window_s")),
    }
    for scale, length in out.items():
        if not length > 0:
            raise ValueError(f"{scale} window length must be positive, got {length}")
    return out


def windows_for_minutes(cfg: Config, window_s: float) -> int:
    """Windows of `window_s` seconds in decision `analysis_minutes` (it must divide evenly)."""
    minutes = float(cfg.decisions.get("analysis_minutes"))
    n = minutes * 60.0 / float(window_s)
    if minutes <= 0 or abs(n - round(n)) > 1e-9:
        raise ValueError(
            f"analysis_minutes={minutes:g} is not a whole number of {window_s:g} s windows"
        )
    return int(round(n))


def make_window_table(
    recording_id: str,
    n_samples: int,
    sfreq: float,
    length_s: float,
    scale: str = "primary",
    days_from_arrest: float = math.nan,
    start_time_of_day_s: float | None = None,
) -> pd.DataFrame:
    """Complete, non-overlapping windows of ONE recording at one scale.

    `clock_hour` is the hour of day at the window start when the EDF header time is known.
    `t_since_rosc_h` and `clock_bin` stay missing: only the calendar day since arrest is known.
    """
    if scale not in SCALES:
        raise ValueError(f"unknown scale {scale!r}")
    length = int(round(length_s * sfreq))
    if length < 1:
        raise ValueError("window must be at least one sample")
    n_win = n_samples // length
    start = np.arange(n_win, dtype=np.int64) * length
    start_s = start / sfreq
    tod = np.nan if start_time_of_day_s is None else float(start_time_of_day_s)
    return pd.DataFrame(
        {
            "recording_id": recording_id,
            "scale": scale,
            "window_idx": np.arange(n_win, dtype=np.int64),
            "start_sample": start,
            "n_samples": np.full(n_win, length, dtype=np.int64),
            "start_s": start_s,
            "stop_s": (start + length) / sfreq,
            "days_from_arrest": float(days_from_arrest),
            "clock_hour": ((tod + start_s) / 3600.0) % 24.0 if np.isfinite(tod) else np.nan,
            "t_since_rosc_h": np.nan,
            "clock_bin": pd.array([pd.NA] * n_win, dtype="Int64"),
        }
    )
