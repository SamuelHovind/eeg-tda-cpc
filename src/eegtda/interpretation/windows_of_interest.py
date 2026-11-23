"""Identify the windows that drive group differences, and pair them with comparison excerpts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from eegtda.config import Config


def extreme_state_windows(cfg: Config, patient_id: str, top_k: int) -> pd.DataFrame:
    """Windows farthest from the patient's cloud centre (candidate artifacts / regime changes)."""
    raise NotImplementedError("Stage 12")


def long_mst_edge_windows(z: np.ndarray, top_k: int) -> pd.DataFrame:
    """Window pairs joined by the longest MST edges (= the longest H0 bars): abrupt jumps,
    isolated artifact windows, or genuine regime changes?"""
    raise NotImplementedError("Stage 12")


def representative_cycles(z: np.ndarray, top_k: int) -> list[np.ndarray]:
    """Window indices of the representative cycles of the longest H1 bars (ripser do_cocycles).
    Then check timestamps: contiguous = single excursion that returned; interleaved = recurrence."""
    raise NotImplementedError("Stage 12")


def matched_comparison_excerpts(cfg: Config, windows: pd.DataFrame) -> pd.DataFrame:
    """For each selected window, a comparison excerpt matched on site and time since ROSC."""
    raise NotImplementedError("Stage 12")
