"""Stage 4: is the connectivity estimate reliable enough to build clouds from?

If estimation noise differs by group it inflates between-window distances differently, and a
noise-dominated group can look MORE dispersed (a spurious "richer repertoire"). So reliability
is measured per patient rather than assumed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eegtda.config import Config


def split_half_vectors(cfg: Config, patient_id: str, window_length_s: int, band: str) -> tuple[np.ndarray, np.ndarray]:
    """Two dwPLI estimates per window from disjoint halves of the window: (Z_a, Z_b).

    Use the contiguous first/second blocks (`dwpli_matrix(..., half="first"/"second")`), which share
    no samples even when sub-epochs overlap; odd/even interleaving shares data under overlap
    (no detectable effect in simulation, but blocks cost nothing). Each half has about K/2
    sub-epochs, so ratios describe noise at half K and are comparable across designs only
    relative to each other. Repeat for every candidate in `cfg.decisions.options("sub_epoch_design")`
    (see docs/dwpli_subepochs.md); K must be the same for all windows within a design."""
    raise NotImplementedError("Stage 4")


def reliability_ratio(z_a: np.ndarray, z_b: np.ndarray) -> float:
    """Within-window disagreement (||z_a - z_b|| over windows) relative to between-window
    distance (typical ||z_a,i - z_a,j||). Small = state differences exceed estimation noise."""
    raise NotImplementedError("Stage 4")


def per_patient_reliability_index(ratio_by_patient: pd.Series) -> pd.Series:
    """Per-patient index used later as a covariate and as a benchmark."""
    raise NotImplementedError("Stage 4")


def run_pilot_grid(cfg: Config, patient_ids: list[str]) -> pd.DataFrame:
    """Reliability across candidate window lengths (cfg.pilot.candidate_window_lengths_s),
    sub-epoch designs (decision `sub_epoch_design`: e.g. 2 s/0 % vs 2 s/50 % overlap, which keeps
    30 s resolution at about the noise of a 60 s window), bands (cfg.connectivity.bands_hz) and
    background class. Use cfg.decisions.override(...) to
    iterate candidates. Must not read outcomes."""
    raise NotImplementedError("Stage 4")
