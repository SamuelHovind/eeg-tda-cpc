"""Primary (shape) analysis: ONE joint test on scale-normalized H0 + H1 persistence landscapes.

Weighting of H0 vs H1 is fixed in discovery (decision `h0_h1_weighting`). H0 and H1 are also
reported separately; raw diagrams / Betti curves are descriptive. The specifically topological
claim of the project rests on this test (the temporal endpoint is recurrence quantification).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eegtda.config import Config


def load_landscape_features(cfg: Config, patient_ids: list[str]) -> pd.DataFrame:
    """One row per patient: flattened normalized H0 and H1 landscapes (+ weights applied)."""
    raise NotImplementedError("Stage 11")


def joint_landscape_test(
    features: pd.DataFrame, outcome: pd.Series, site: pd.Series, n_permutations: int, rng: np.random.Generator
) -> dict[str, float]:
    """Site-stratified permutation test on group-mean landscape distances (outcome permuted
    within site). Returns joint, H0-only and H1-only statistics and p-values."""
    raise NotImplementedError("Stage 11")


def ordinal_landscape_model(
    features: pd.DataFrame, outcome: pd.Series, covariates: pd.DataFrame, n_components: int
) -> dict[str, object]:
    """Alternative primary: ordinal model (statsmodels OrderedModel) on a FIXED number of
    landscape principal components. Effect sizes with CIs, consistency of sign across sites."""
    raise NotImplementedError("Stage 11")
