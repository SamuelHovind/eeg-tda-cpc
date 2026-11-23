"""Descriptive, interpretable readouts of a diagram. Not primary hypotheses."""

from __future__ import annotations

import numpy as np


def longest_bar(dgm: np.ndarray) -> float:
    raise NotImplementedError("Stage 7")


def h1_death_birth_ratio(dgm_h1: np.ndarray) -> float:
    """Max death/birth over H1 bars: scale-free; the quantity that separated a real loop from
    noise in the simulations."""
    raise NotImplementedError("Stage 7")


def total_persistence(dgm: np.ndarray) -> float:
    raise NotImplementedError("Stage 7")
