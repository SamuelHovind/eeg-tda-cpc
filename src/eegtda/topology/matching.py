"""Edge-profile reliability and reliability-capped ("noise-matched") readouts (pipeline v2).

Why (project note on the independent critique, 2026-12-04): with the same network, a rank-filtration
readout drifts toward its null as the in-band signal-to-noise ratio falls, because the edge order
becomes less reliable, not because the arrangement changes. Low amplitude goes with poor outcome,
so this alone can create a readout-outcome association.

edge-profile reliability  how well the patient-mean edge vector of the first half of the used
                          sub-epochs matches that of the second half: r = corr over the 171 edges,
                          Spearman-Brown 2r / (1 + r) (0 if r <= 0). Stage 6 stores it as
                          nu_edge_reliability.

capped readout            Stage 9 sensitivity analysis (decision matching_reliability_target, set
                          from the pilot): for a patient whose reliability exceeds the target,
                          Gaussian noise is added to the edge vectors until the patient-mean vector's
                          reliability equals the target, and the readout is averaged over draws.
                          Patients at or below the target keep their readout unchanged, so nobody is
                          excluded (one-sided matching). The same noise is added to the surrogate
                          vectors when the null is the surrogate null. This changes the question for
                          this analysis only: arrangement among patients whose edge pattern is
                          (at most) equally reliable.

Noise: with v the across-edge variance of the patient-mean vector and rho its reliability, the
signal variance is rho v; adding variance a = rho v / target - v gives reliability target. For the
window-mean aggregation each of the W windows gets variance a W, so the patient mean gets a.
"""

from __future__ import annotations

import math

import numpy as np

from eegtda.topology.candidates import CANDIDATE_RANKINGS, h1_readouts
from eegtda.topology.graph_topology import RankNull, null_from_ranked, perm_null, ranking_input


def spearman_brown(r: float) -> float:
    if not np.isfinite(r):
        return math.nan
    return 2 * r / (1 + r) if r > 0 else 0.0


def edge_profile_reliability(halves: np.ndarray) -> float:
    """Reliability of the patient-mean edge vector from halves (W, 2, E); NaN if not computable."""
    h = np.asarray(halves, dtype=float)
    if h.ndim != 3 or h.shape[1] != 2 or not np.isfinite(h).all():
        return math.nan
    a, b = h[:, 0].mean(axis=0), h[:, 1].mean(axis=0)
    if a.std() == 0 or b.std() == 0:
        return math.nan
    return spearman_brown(float(np.corrcoef(a, b)[0, 1]))


def parse_key(key: str) -> tuple[str, str, str, str]:
    """'cand_noderes_dist_surr_win_auc' -> ('noderes_dist', 'surr', 'win', 'auc')."""
    if not key.startswith("cand_"):
        raise ValueError(f"not a candidate key: {key!r}")
    tag, null, agg, readout = key[len("cand_"):].rsplit("_", 3)
    if tag not in CANDIDATE_RANKINGS:
        raise ValueError(f"unknown ranking tag in {key!r}")
    return tag, null, agg, readout


def single_candidate(
    z: np.ndarray,
    key: str,
    grid: np.ndarray,
    n_levels: int,
    nulls: dict[str, RankNull],
    rng: np.random.Generator,
    n_perm: int,
    surrogates: np.ndarray | None = None,
    n_static_draws: int = 200,
    max_null_vectors: int | None = None,
) -> float:
    """One candidate readout (topology/candidates.py logic for a single key). z (W, E);
    surrogates (W, S, E) for the surrogate null; `max_null_vectors` subsamples the pooled
    surrogates of the window-mean surrogate null (cost)."""
    tag, null_kind, agg, readout = parse_key(key)
    ranking, distance = CANDIDATE_RANKINGS[tag]
    z = np.atleast_2d(np.asarray(z, dtype=float))
    w, e = z.shape

    def rank(v: np.ndarray) -> np.ndarray:
        return ranking_input(v, ranking, distance)

    if null_kind == "own":
        def null_for(v: np.ndarray) -> RankNull:
            if ranking == "residual_perm":
                return perm_null(v, grid, n_levels, n_perm, rng, distance, h1_only=True)
            return nulls[tag]
    elif null_kind == "surr":
        if surrogates is None:
            return math.nan
        surr = np.asarray(surrogates, dtype=float)
        if surr.ndim != 3 or surr.shape[0] != w or surr.shape[1] == 0 or not np.isfinite(surr).all():
            return math.nan
        if agg == "win":
            pooled = surr.reshape(-1, e)
            if max_null_vectors and pooled.shape[0] > max_null_vectors:
                pooled = pooled[rng.choice(pooled.shape[0], max_null_vectors, replace=False)]
            sn = null_from_ranked([rank(s) for s in pooled], grid, n_levels, ranking, distance, True)
        else:
            draws = rng.integers(surr.shape[1], size=(n_static_draws, w))
            static = surr[np.arange(w)[None, :], draws].mean(axis=1)
            sn = null_from_ranked([rank(s) for s in static], grid, n_levels, ranking, distance, True)

        def null_for(v: np.ndarray) -> RankNull:
            return sn
    else:
        raise ValueError(f"unknown null {null_kind!r} in {key!r}")

    if agg == "win":
        return float(np.mean([float(h1_readouts(rank(v), grid, null_for(v))[readout]) for v in z]))
    if agg == "static":
        zbar = z.mean(axis=0)
        return float(h1_readouts(rank(zbar), grid, null_for(zbar))[readout])
    raise ValueError(f"unknown aggregation {agg!r} in {key!r}")


def added_variance(z: np.ndarray, halves: np.ndarray, target: float) -> tuple[float, float]:
    """(reliability, variance to add to the patient-mean vector; 0 if at or below target)."""
    rho = edge_profile_reliability(halves)
    if not np.isfinite(rho):
        return rho, math.nan
    v = float(np.atleast_2d(np.asarray(z, dtype=float)).mean(axis=0).var())
    return rho, max(rho * v / float(target) - v, 0.0)


def capped_readout(
    z: np.ndarray,
    halves: np.ndarray,
    key: str,
    target: float,
    grid: np.ndarray,
    n_levels: int,
    nulls: dict[str, RankNull],
    rng: np.random.Generator,
    draws: int = 10,
    n_perm: int = 20,
    surrogates: np.ndarray | None = None,
    n_static_draws: int = 40,
    max_null_vectors: int = 40,
) -> dict[str, float]:
    """The readout of `key` after capping the patient's edge-profile reliability at `target`.
    {'value', 'reliability', 'added_variance', 'capped' (1.0 if noise was added)}."""
    if not 0.0 < float(target) < 1.0:
        raise ValueError("target reliability must be in (0, 1)")
    z = np.atleast_2d(np.asarray(z, dtype=float))
    w = z.shape[0]
    rho, a = added_variance(z, halves, target)
    out = {"reliability": rho, "added_variance": a, "capped": float(a > 0) if np.isfinite(a) else math.nan}
    if not np.isfinite(a):
        return {**out, "value": math.nan}
    kw = dict(n_static_draws=n_static_draws, max_null_vectors=max_null_vectors)
    if a == 0.0:
        return {**out, "value": single_candidate(z, key, grid, n_levels, nulls, rng, n_perm,
                                                  surrogates, **kw)}  # fmt: skip
    sd = math.sqrt(a * w)
    surr = None if surrogates is None else np.asarray(surrogates, dtype=float)
    vals = []
    for _ in range(int(draws)):
        zn = z + rng.normal(0.0, sd, size=z.shape)
        sn = None if surr is None else surr + rng.normal(0.0, sd, size=surr.shape)
        vals.append(single_candidate(zn, key, grid, n_levels, nulls, rng, n_perm, sn, **kw))
    return {**out, "value": float(np.mean(vals))}
