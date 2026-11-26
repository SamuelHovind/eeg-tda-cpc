"""Synthetic patient cohorts with REAL persistence landscapes, for testing Stage 11.

Each patient is a cloud of connectivity-like points; the CPC group shifts a latent property:

* ``none``      - no group difference;
* ``dimension`` - the number of active dimensions falls with CPC. Scale-normalized topology
                  changes, but so does a classical benchmark (participation ratio), so topology
                  should NOT add anything beyond the benchmarks;
* ``shape``     - a growing share of points lies on a ring while the covariance is kept isotropic
                  (trace and participation ratio unchanged): a topological difference the classical
                  spread/dimension benchmarks cannot see directly.

Benchmarks are computed from the cloud the way Stage 9 will (trace, participation ratio, mean
nearest-neighbour distance, raw H0 total persistence) plus a noisy amplitude proxy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist

from eegtda.stats.inputs import StatsData
from eegtda.topology.landscapes import betti_curve, persistence_landscape
from eegtda.topology.normalize import scale_normalize
from eegtda.topology.persistence import rips_diagrams
from eegtda.utils.compat import zip_strict

GRID = np.linspace(0.0, 1.6, 80)
N_LEVELS = 3
SIGMA = 0.35
RING_R = 0.6


def _cloud(rng: np.random.Generator, cpc: int, effect: str, n_pts: int, dim: int, strength: float) -> np.ndarray:
    x = rng.standard_normal((n_pts, dim)) * SIGMA
    if effect == "dimension":
        k = int(np.clip(round(9 - 2.0 * strength * (cpc - 3) + rng.normal(0, 1.2)), 3, dim))
        x[:, k:] *= 0.15
    elif effect == "shape":
        share = float(np.clip(0.7 * strength * (cpc - 1) / 4 + rng.normal(0, 0.06), 0.0, 0.9))
        n_ring = int(round(share * n_pts))
        if n_ring:
            g2 = max(SIGMA**2 - share * RING_R**2 / 2, 0.002) / max(1 - share, 1e-6)
            x[:, :2] = rng.standard_normal((n_pts, 2)) * np.sqrt(g2)
            theta = rng.uniform(0, 2 * np.pi, n_ring)
            ring = rng.standard_normal((n_ring, dim)) * 0.04
            ring[:, 0] += RING_R * np.cos(theta)
            ring[:, 1] += RING_R * np.sin(theta)
            x[:n_ring] = ring + np.where(np.arange(dim) >= 2, x[:n_ring], 0.0)
    return x


def _benchmarks(rng: np.random.Generator, x: np.ndarray) -> dict[str, float]:
    cov = np.cov(x.T)
    ev = np.linalg.eigvalsh(cov)
    d = cdist(x, x)
    np.fill_diagonal(d, np.inf)
    mst = minimum_spanning_tree(cdist(x, x)).sum()
    return {
        "spread_trace": float(np.trace(cov)),
        "participation_ratio": float(ev.sum() ** 2 / np.sum(ev**2)),
        "mean_nn_distance": float(d.min(axis=1).mean()),
        "raw_h0_total": float(mst),
        "amplitude_proxy": float(np.log(np.sqrt(np.trace(cov))) + 0.3 * rng.standard_normal()),
    }


def make_cohort(
    effect: str = "none", n_per_cpc: int = 30, n_pts: int = 120, dim: int = 12, seed: int = 0,
    strength: float = 1.0,
) -> StatsData:
    rng = np.random.default_rng(seed)
    cpcs = np.repeat([1, 2, 3, 4, 5], n_per_cpc)
    n = len(cpcs)
    lands = {h: [] for h in (0, 1)}
    bettis = {h: [] for h in (0, 1)}
    bench = []
    for c in cpcs:
        x = _cloud(rng, int(c), effect, n_pts, dim, strength)
        bench.append(_benchmarks(rng, x))
        dg = rips_diagrams(scale_normalize(x), maxdim=1)
        for h in (0, 1):
            lands[h].append(persistence_landscape(dg[h], GRID, N_LEVELS))
            bettis[h].append(betti_curve(dg[h], GRID)[None, :])
    curves = {}
    for h in (0, 1):
        curves[f"landscape_h{h}_norm"] = np.stack(lands[h])
        curves[f"betti_h{h}_norm"] = np.stack(bettis[h])
    sex = rng.integers(0, 2, n).astype(float)
    layout = rng.choice(["A", "B", "C"], n)
    ids = np.array([f"P{i:04d}" for i in range(n)], dtype=object)
    return StatsData(
        patient_ids=ids,
        cpc=cpcs.astype(int),
        grid=GRID,
        curves=curves,
        benchmarks=pd.DataFrame(bench, index=ids),
        covariates=pd.DataFrame({"sex_M": sex}, index=ids),
        strata=np.array([f"{int(s)}|{lab}" for s, lab in zip_strict(sex, layout)], dtype=object),
        layout=layout.astype(object),
    )
