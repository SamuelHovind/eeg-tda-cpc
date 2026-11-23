"""Stage 5: metric and projection check.

Default: Euclidean distance on the full 171-d edge vectors. A pooled PCA is dominated by
between-patient differences and can discard exactly the within-patient variation the clouds are
meant to capture, so PCA is kept only if a patient-weighted version preserves within-patient
distances.
"""

from __future__ import annotations

import numpy as np

from eegtda.config import Config


def fit_patient_weighted_pca(cfg: Config, patient_ids: list[str], n_components: int):  # -> sklearn PCA
    """PCA fitted with equal weight per patient (discovery data only)."""
    raise NotImplementedError("Stage 5")


def compare_distances(z_full: np.ndarray, z_projected: np.ndarray) -> dict[str, float]:
    """Within one patient: rank correlation of pairwise distances (full vs projected) and the
    bottleneck distance between the two persistence diagrams."""
    raise NotImplementedError("Stage 5")


def decide_pca(cfg: Config, patient_ids: list[str]) -> dict[str, object]:
    """Summarize across pilot patients; proposes `use_pca` / `pca_n_components`."""
    raise NotImplementedError("Stage 5")
