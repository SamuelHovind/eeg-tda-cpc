"""Vietoris-Rips persistence, maxdim=1, via Ripser.

Reading guide (from the project discussion):
  - H0 deaths are exactly the MST edge lengths: a well-founded multi-scale dispersion profile and
    a positive control, NOT a novelty claim. Test its incremental value against spread,
    participation ratio and nearest-neighbour distance.
  - H1 under noise yields hundreds of short bars whose count/total grow with dimension, so total
    H1 persistence is another dimension proxy. The primary test uses whole landscapes; the
    longest-bar readouts live in topology.readouts and are descriptive.
"""

from __future__ import annotations

import numpy as np

from eegtda.config import Config


def rips_diagrams(x: np.ndarray, maxdim: int = 1, coeff: int = 2) -> list[np.ndarray]:
    """Ripser diagrams [H0, H1] for one point cloud (lazy-import ripser)."""
    raise NotImplementedError("Stage 7")


def patient_topology(cfg: Config, z: np.ndarray, subsample_indices: np.ndarray) -> dict[str, np.ndarray]:
    """For each subsample, on raw and scale-normalized clouds: diagrams -> H0/H1 landscapes and
    Betti curves. Returns subsample-averaged arrays (patient = unit of inference), keyed e.g.
    'landscape_h0_norm', 'landscape_h1_norm', 'betti_h0_raw', ... Applies the locked PCA decision."""
    raise NotImplementedError("Stage 7")
