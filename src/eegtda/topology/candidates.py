"""Stage 4 candidate readouts for the pilot (primary band): every combination of

  ranking      raw | noderes | noderes_dist | residperm | residperm_dist
               (graph_topology.ranking_input; _dist = residual fit with the scalp-distance term)
  null         own   fixed random-order null (raw, noderes*) or the window's own shuffle null
                     (residperm*)
               surr  built from the patient's Stage 3 surrogate edge vectors, passed through the
                     same ranking: a null matched to this recording's noise (noisy electrodes
                     included), with the real coupling destroyed
  aggregation  win     mean over the selected windows of the per-window readouts (Stage 4: all
                       usable windows, up to topology.max_windows)
               static  readouts of the patient-mean edge vector of the static windows (Stage 4:
                       the fixed analysis_minutes subset, so every patient's mean has the same
                       noise; more windows would change the readout, not only its noise)
  readout      auc     area under the excess Betti-1 curve (rank filtration)
               maxpers longest H1 bar (in edge density)
               bars    number of H1 bars longer than the null's 95th percentile of the longest bar

Keys (all numpy arrays; NaN where a null is unavailable, e.g. Stage 3 run without surrogates):
  cand_{ranking}_{null}_{agg}_{readout}         patient value (0-d)
  cand_{ranking}_{null}_{agg}_excess            excess Betti-1 curve (G,)
  cand_{ranking}_{null}_win_{readout}_windows   per-window values (n_windows,), for reliability
  cand_{ranking}_{null}_static_{readout}_h1/_h2 static readout of the first / second half-sub-epoch
                                                means, for split-half reliability
  cand_has_surrogates                           0-d bool

The surrogate null for `win` pools the selected windows' surrogates (a random subset of at most
`max_pooled` vectors); for `static` it uses `n_static_draws` means over the static windows of one
randomly drawn surrogate per window. The decisions
`edge_ranking`, `residual_terms`, `topology_null`, `topology_aggregation` and `primary_readout`
only say which candidate Stage 9 treats as primary; all are always computed, so the pilot can
compare them without rerunning. Static halves use the full-data nulls (noise level differs, which
only matters for the surrogate null; used for reliability only).
"""

from __future__ import annotations

import numpy as np

from eegtda.topology.graph_topology import (
    RankNull,
    _trapezoid,
    edge_filtration,
    flag_persistence,
    null_from_ranked,
    perm_null,
    rank_null,
    ranking_input,
)
from eegtda.topology.landscapes import betti_curve

CANDIDATE_RANKINGS: dict[str, tuple[str, bool]] = {
    "raw": ("raw", False),
    "noderes": ("node_residual", False),
    "noderes_dist": ("node_residual", True),
    "residperm": ("residual_perm", False),
    "residperm_dist": ("residual_perm", True),
}
NULLS: tuple[str, ...] = ("own", "surr")
AGGREGATIONS: tuple[str, ...] = ("win", "static")
READOUTS: tuple[str, ...] = ("auc", "maxpers", "bars")
# decision value -> key part (Stage 9 picks the primary candidate from these)
DECISION_TO_KEY = {
    "topology_null": {"own": "own", "surrogate": "surr"},
    "topology_aggregation": {"window_mean": "win", "patient_mean": "static"},
    "primary_readout": {"auc_excess": "auc", "max_pers": "maxpers", "n_bars_above_null": "bars"},
}


def candidate_tag(ranking: str, distance: bool) -> str:
    """Key part for (edge_ranking, distance term)."""
    for tag, spec in CANDIDATE_RANKINGS.items():
        if spec == (ranking, distance):
            return tag
    raise ValueError(f"no candidate for ranking {ranking!r} with distance={distance}")


def primary_key(decisions: dict[str, object]) -> str:
    """cand_ key prefix of the primary readout, e.g. 'cand_noderes_own_win_auc', from the decision
    values (edge_ranking, residual_terms, topology_null, topology_aggregation, primary_readout)."""
    tag = candidate_tag(
        str(decisions["edge_ranking"]), decisions["residual_terms"] == "node_distance"
    )
    null = DECISION_TO_KEY["topology_null"][str(decisions["topology_null"])]
    agg = DECISION_TO_KEY["topology_aggregation"][str(decisions["topology_aggregation"])]
    readout = DECISION_TO_KEY["primary_readout"][str(decisions["primary_readout"])]
    return f"cand_{tag}_{null}_{agg}_{readout}"


def h1_readouts(ranked: np.ndarray, grid: np.ndarray, null: RankNull) -> dict[str, np.ndarray]:
    """Excess Betti-1 curve and the three H1 scalars of one ranked edge vector against `null`."""
    _, h1 = flag_persistence(edge_filtration(ranked, "norm"))
    excess = betti_curve(h1, grid) - null.curves["betti_h1"][0]
    pers = (h1[:, 1] - h1[:, 0]) if h1.size else np.zeros(0)
    return {
        "excess": excess,
        "auc": np.array(float(_trapezoid(excess, grid))),
        "maxpers": np.array(float(pers.max()) if pers.size else 0.0),
        "bars": np.array(float((pers > null.max_pers_h1_q95).sum())),
    }


def fixed_nulls(
    n: int, grid: np.ndarray, n_levels: int, n_orders: int, seed: int
) -> dict[str, RankNull]:
    """Random-order nulls of the rankings that have one (raw, noderes, noderes_dist)."""
    return {
        tag: rank_null(n, grid, n_levels, n_orders=n_orders, seed=seed, ranking=r, distance=d)
        for tag, (r, d) in CANDIDATE_RANKINGS.items()
        if r != "residual_perm"
    }


def _nan_block(grid: np.ndarray, n_windows: int) -> dict[str, np.ndarray]:
    g = np.full(grid.size, np.nan)
    return {
        "excess": g,
        **{r: np.array(np.nan) for r in READOUTS},
        "_windows": np.full(n_windows, np.nan),
    }


def patient_candidates(
    z: np.ndarray,
    grid: np.ndarray,
    n_levels: int,
    nulls: dict[str, RankNull],
    rng: np.random.Generator,
    n_perm: int,
    halves: np.ndarray | None = None,
    surrogates: np.ndarray | None = None,
    n_static_draws: int = 200,
    static_index: np.ndarray | None = None,
    max_pooled: int | None = None,
) -> dict[str, np.ndarray]:
    """All candidate readouts of one patient's selected windows.

    z (W, E) edge vectors; halves (W, 2, E) or None; surrogates (W, S, E) or None (or all-NaN);
    nulls from `fixed_nulls`; rng for the shuffle and static-surrogate draws; n_perm shuffles per
    vector for the residperm own null; static_index: rows of z for the static aggregation (default
    all); max_pooled: cap on the pooled surrogate vectors of the window-mean surrogate null.
    """
    z = np.atleast_2d(np.asarray(z, dtype=float))
    w = z.shape[0]
    si = np.arange(w) if static_index is None else np.asarray(static_index, dtype=int)
    if si.size == 0 or si.min() < 0 or si.max() >= w:
        raise ValueError("static_index must select rows of z")
    grid = np.asarray(grid, dtype=float)
    have_surr = (
        surrogates is not None
        and np.asarray(surrogates).ndim == 3
        and np.asarray(surrogates).shape[1] > 0
        and bool(np.isfinite(np.asarray(surrogates, dtype=float)).all())
    )
    if have_surr:
        surr = np.asarray(surrogates, dtype=float)
        if surr.ndim != 3 or surr.shape[0] != w or surr.shape[2] != z.shape[1]:
            raise ValueError(f"surrogates must have shape ({w}, S, {z.shape[1]}), got {surr.shape}")
        pooled = surr.reshape(-1, z.shape[1])
        draws = rng.integers(surr.shape[1], size=(n_static_draws, si.size))
        static_surr = surr[si[None, :], draws].mean(axis=1)  # (draws, E)
        if max_pooled is not None and pooled.shape[0] > max_pooled:
            pooled = pooled[np.sort(rng.choice(pooled.shape[0], max_pooled, replace=False))]
    zbar = z[si].mean(axis=0)
    hbar = None if halves is None else np.asarray(halves, dtype=float)[si].mean(axis=0)  # (2, E)

    out: dict[str, np.ndarray] = {"cand_has_surrogates": np.array(bool(have_surr))}
    for tag, (ranking, distance) in CANDIDATE_RANKINGS.items():

        def rank(v: np.ndarray, ranking: str = ranking, distance: bool = distance) -> np.ndarray:
            return ranking_input(v, ranking, distance)

        def own(
            v: np.ndarray, tag: str = tag, ranking: str = ranking, distance: bool = distance
        ) -> RankNull:
            if ranking == "residual_perm":
                return perm_null(v, grid, n_levels, n_perm, rng, distance, h1_only=True)
            return nulls[tag]

        surr_null: RankNull | None = None
        static_surr_null: RankNull | None = None

        def pick(kind: str, v: np.ndarray, sn: RankNull | None, own=own) -> RankNull:
            if kind == "own":
                return own(v)
            assert sn is not None  # only reached with surrogates
            return sn

        if have_surr:
            surr_null = null_from_ranked(
                [rank(s) for s in pooled], grid, n_levels, ranking, distance, True
            )
            static_surr_null = null_from_ranked(
                [rank(s) for s in static_surr], grid, n_levels, ranking, distance, True
            )
        for null_kind in NULLS:
            # per-window readouts -> win aggregation
            if null_kind == "surr" and not have_surr:
                blk = _nan_block(grid, w)
            else:
                per = [h1_readouts(rank(v), grid, pick(null_kind, v, surr_null)) for v in z]
                blk = {
                    "excess": np.mean([p["excess"] for p in per], axis=0),
                    **{r: np.array(float(np.mean([float(p[r]) for p in per]))) for r in READOUTS},
                }
                for r in READOUTS:
                    out[f"cand_{tag}_{null_kind}_win_{r}_windows"] = np.array(
                        [float(p[r]) for p in per]
                    )
            if "_windows" in blk:
                for r in READOUTS:
                    out[f"cand_{tag}_{null_kind}_win_{r}_windows"] = blk["_windows"]
            out[f"cand_{tag}_{null_kind}_win_excess"] = blk["excess"]
            for r in READOUTS:
                out[f"cand_{tag}_{null_kind}_win_{r}"] = blk[r]
            # static aggregation (patient-mean vector) and its halves
            if null_kind == "surr" and not have_surr:
                sb = _nan_block(grid, 0)
                out[f"cand_{tag}_surr_static_excess"] = sb["excess"]
                for r in READOUTS:
                    out[f"cand_{tag}_surr_static_{r}"] = sb[r]
                    out[f"cand_{tag}_surr_static_{r}_h1"] = sb[r]
                    out[f"cand_{tag}_surr_static_{r}_h2"] = sb[r]
                continue
            st = h1_readouts(rank(zbar), grid, pick(null_kind, zbar, static_surr_null))
            out[f"cand_{tag}_{null_kind}_static_excess"] = st["excess"]
            for r in READOUTS:
                out[f"cand_{tag}_{null_kind}_static_{r}"] = st[r]
            for i, label in enumerate(("h1", "h2")):
                if hbar is None:
                    vals = {r: np.array(np.nan) for r in READOUTS}
                else:
                    vals = h1_readouts(
                        rank(hbar[i]), grid, pick(null_kind, hbar[i], static_surr_null)
                    )
                for r in READOUTS:
                    out[f"cand_{tag}_{null_kind}_static_{r}_{label}"] = vals[r]
    return out
