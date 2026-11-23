"""Exploratory Mapper atlas (KeplerMapper). Outcome-blind, frozen, and not a primary result.

Design rules from the discussion:
  - ONE shared atlas built on discovery data with equal patient contributions (per-patient graphs
    are not comparable); the assignment rule is frozen before windows from other patients are assigned.
  - Mapper edges reflect shared observations across overlapping cover elements, NOT transitions.
    Transitions need timestamps and an explicit assignment rule; unassigned windows are allowed.
  - Occupancy/occupancy entropy are invariant to window shuffling: they are NOT temporal measures.
  - Build raw and within-patient-centred variants (raw captures location, centred captures
    dynamics); check node purity (a node dominated by one patient is a patient, not a state).
  - Compare against simple clustering before claiming Mapper adds anything.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from eegtda.config import Config
from eegtda.utils.outcome_guard import outcome_blind


def build_atlas(cfg: Config, patient_ids: list[str], variant: str = "raw") -> Any:
    """variant in cfg.mapper.variants; runs a small cover grid with bootstrapped atlases."""
    with outcome_blind():
        raise NotImplementedError("Stage 12")


def assign_windows(atlas: Any, z: np.ndarray) -> np.ndarray:
    """Frozen assignment of windows to nodes (-1 = unassigned)."""
    raise NotImplementedError("Stage 12")


def node_purity(atlas: Any, patient_of_window: np.ndarray) -> np.ndarray:
    """Share of each node's windows from its dominant patient."""
    raise NotImplementedError("Stage 12")


def compare_with_clustering(cfg: Config, atlas: Any, z: np.ndarray) -> dict[str, float]:
    """Agreement/information of the atlas relative to k-means (cfg.mapper.compare_with)."""
    raise NotImplementedError("Stage 12")
