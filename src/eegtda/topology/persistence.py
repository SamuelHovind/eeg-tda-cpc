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
from eegtda.topology.landscapes import betti_curve, make_grid, persistence_landscape
from eegtda.topology.normalize import median_pairwise_distance


def rips_diagrams(x: np.ndarray, maxdim: int = 1, coeff: int = 2) -> list[np.ndarray]:
    """Ripser diagrams [H0, H1, ...] for one point cloud (lazy-import ripser)."""
    from ripser import ripser

    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] < 3:
        raise ValueError("Need an (n, d) cloud with at least three points")
    return list(ripser(x, maxdim=maxdim, coeff=coeff)["dgms"])


def landscape_settings(cfg: Config) -> tuple[np.ndarray, np.ndarray | None, int]:
    """(normalized grid, raw grid or None, n_levels) from the locked decisions.

    `landscape_grid` is {start, stop, n_points} on scale-normalized distances (median pairwise
    distance = 1). An optional `raw_scale` (cohort-level constant, fixed in discovery) puts the
    raw-scale landscapes on grid * raw_scale; without it no raw landscapes are produced.
    """
    spec = cfg.decisions.get("landscape_grid")
    grid = make_grid(spec)
    raw_scale = spec.get("raw_scale") if isinstance(spec, dict) else None
    raw_grid = grid * float(raw_scale) if raw_scale else None
    return grid, raw_grid, int(cfg.decisions.get("landscape_n_levels"))


def patient_topology(
    cfg: Config, z: np.ndarray, subsample_indices: np.ndarray
) -> dict[str, np.ndarray]:
    """For each subsample: Rips diagrams -> H0/H1 landscapes and Betti curves on the scale-normalized
    cloud (and on the raw cloud when a raw scale is locked). Returns subsample-averaged arrays
    (patient = unit of inference):

        'landscape_h0_norm', 'landscape_h1_norm'   (n_levels, n_grid)
        'betti_h0_norm',     'betti_h1_norm'       (1, n_grid)
        'landscape_h0_raw', ... (only with a locked raw_scale)
        'scale'                                    (1,) mean median-pairwise-distance (benchmark)

    Rips persistence scales linearly with the cloud, so the diagram is computed once and
    divided by the cloud's median pairwise distance rather than recomputed.
    The PCA projection of Stage 5 is not applied here yet (use_pca must be false).
    """
    if cfg.decisions.get("use_pca"):
        raise NotImplementedError("use_pca=true needs the Stage 5 projector; not implemented yet")
    grid, raw_grid, n_levels = landscape_settings(cfg)
    idx = np.atleast_2d(np.asarray(subsample_indices))
    acc: dict[str, list[np.ndarray]] = {}
    scales = []

    def put(key: str, value: np.ndarray) -> None:
        acc.setdefault(key, []).append(value)

    for row in idx:
        cloud = np.asarray(z)[row]
        scale = median_pairwise_distance(cloud)
        if not scale > 0:
            raise ValueError("Degenerate subsample: median pairwise distance is zero")
        scales.append(scale)
        for h, dgm in enumerate(rips_diagrams(cloud, maxdim=1)):
            norm = dgm / scale
            put(f"landscape_h{h}_norm", persistence_landscape(norm, grid, n_levels))
            put(f"betti_h{h}_norm", betti_curve(norm, grid)[None, :])
            if raw_grid is not None:
                put(f"landscape_h{h}_raw", persistence_landscape(dgm, raw_grid, n_levels))
                put(f"betti_h{h}_raw", betti_curve(dgm, raw_grid)[None, :])
    out = {k: np.mean(v, axis=0) for k, v in acc.items()}
    out["scale"] = np.array([np.mean(scales)])
    return out
