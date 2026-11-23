"""Non-overlapping windows and gap-free runs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from eegtda.config import Config


def make_window_table(cfg: Config, recording_id: str, n_samples: int, sfreq: float) -> pd.DataFrame:
    """Non-overlapping windows of decisions['window_length_s'] for ONE recording, with the
    recording's days_from_arrest. Hour-resolution `t_since_rosc_h` / `clock_bin` depend on the epoch
    decision (docs/dataset.md)."""
    raise NotImplementedError("Stage 2")


def contiguous_runs(window_table: pd.DataFrame) -> list[np.ndarray]:
    """Index arrays of consecutive valid windows with no gap. Required by Stage 8: artifact
    removal creates gaps, and lagged pairs must never span one, nor a boundary between EDF files."""
    raise NotImplementedError("Stage 2")
