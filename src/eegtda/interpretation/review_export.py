"""Blinded EEG review packets for a neurophysiologist (ACNS terminology)."""

from __future__ import annotations

import pandas as pd

from eegtda.config import Config


def export_review_packet(cfg: Config, selected: pd.DataFrame, comparison: pd.DataFrame) -> None:
    """Write excerpts (selected + comparison, shuffled) with outcome, group and feature values
    STRIPPED, plus a separate key file held back until labelling is complete. Labels to collect:
    background continuity, reactivity, sleep-like features, discharges, artifact, other."""
    raise NotImplementedError("Stage 12")
