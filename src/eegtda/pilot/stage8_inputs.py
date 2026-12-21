"""Stage 7, for Stage 8: the aggregates the outside validation needs to simulate cohorts that look
like the real one (pipeline v2). Outcome-blind: no CPC is read.

  n_pilot                pilot patients with topology and Stage 6 rows
  share_non_suppressed   share with bm_suppression < stats.suppression_max (the Stage 9 population)
  share_min_8, share_min_16
                         share with at least 8 / 16 usable primary-band minutes
  blocks[tag_agg]        for each ranking x aggregation: the columns the Stage 9 models use besides
                         the readout (clique counts of that ranking, bm_ classical measures, the nu_
                         covariates of covariate_set) and their correlation matrix over patients
                         and `reliability`: split-half (odd vs even windows, Spearman-Brown) of
                         the clique counts and the graph measures (bm_mean_dwpli, bm_clustering,
                         bm_log_path_length, bm_efficiency); null where it cannot be split (spectral
                         measures, covariates). Stage 8 needs it for the residual-confounding
                         scenario: a comparator measured with error leaves part of its construct
                         unadjusted.
                         Since 2026-12-14 the block also holds the Stage 9 signal-quality
                         adjusters (stats.snr_adjusters) that are not already in it
                         (`adjuster_only`, e.g. nu_edge_reliability), so that Stage 8 fits the same
                         M0 spline terms as Stage 9's incremental test.
  adjusters, adjuster_only, spline_knots
                         stats.snr_adjusters, those added to the block for that reason, and
                         stats.spline_knots
  candidates[key]        per candidate: n, mean, SD, share of zeros, quantiles at 2.5 %, 5 %, ...,
                         97.5 % (no minimum or maximum: those are single patients), and the
                         readout's correlations with the block columns

Written into pilot_report.json as `stage8_inputs`; the export masks it like everything else.
"""

from __future__ import annotations

import numpy as np

from eegtda.config import Config
from eegtda.pilot.common import PatientInputs
from eegtda.stats.data import CLIQUE_COLUMNS, clique_summary
from eegtda.topology.candidates import AGGREGATIONS, CANDIDATE_RANKINGS, NULLS, READOUTS
from eegtda.topology.graph_topology import ranking_input

QUANTILE_LEVELS = np.round(np.arange(0.025, 0.976, 0.025), 3)


def _corr(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0)
    xs = (x - x.mean(axis=0)) / np.where(sd > 1e-12, sd, 1.0)
    c = xs.T @ xs / x.shape[0]
    np.fill_diagonal(c, 1.0)
    return c


GRAPH_COLUMNS = ("bm_mean_dwpli", "bm_clustering", "bm_log_path_length", "bm_efficiency")


def _split_half(a: np.ndarray, b: np.ndarray) -> float | None:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5 or a[ok].std() == 0 or b[ok].std() == 0:
        return None
    r = float(np.corrcoef(a[ok], b[ok])[0, 1])
    return max(2 * r / (1 + r), 0.0) if r > -1 else 0.0


def _graph(z: np.ndarray) -> np.ndarray:
    from eegtda.benchmarks.graph_measures import window_graph_measures

    per = [window_graph_measures(row) for row in z]
    return np.array([z.mean(), np.mean([p["clustering"] for p in per]),
                     np.nanmean([p["log_path_length"] for p in per]),
                     np.mean([p["efficiency"] for p in per])])  # fmt: skip


def _halves(p: PatientInputs) -> tuple[np.ndarray, np.ndarray] | None:
    return (p.z[0::2], p.z[1::2]) if len(p.z) >= 2 else None


def stage8_inputs(cfg: Config, inputs: list[PatientInputs]) -> dict:
    covs = [c for c in cfg.decisions.get("covariate_set") if str(c).startswith("nu_")]
    usable = [p for p in inputs if p.benchmarks is not None and p.noise is not None]
    out: dict = {
        "n_pilot": len(usable),
        "covariates": covs,
        "quantile_levels": QUANTILE_LEVELS.tolist(),
        "adjusters": list(cfg.stats.snr_adjusters or []),
        "spline_knots": int(cfg.stats.spline_knots),
    }
    if len(usable) < 5:
        out["available"] = False
        return out
    bm_cols = sorted(usable[0].benchmarks or {})
    supp = np.array([(p.benchmarks or {}).get("bm_suppression", np.nan) for p in usable])
    out["share_non_suppressed"] = float(
        np.mean(np.isfinite(supp) & (supp < cfg.stats.suppression_max))
    )
    minutes = np.array([(p.noise or {}).get("nu_recorded_min", np.nan) for p in usable])
    usable_min = minutes * (
        1 - np.array([(p.noise or {}).get("nu_frac_unusable", 0.0) for p in usable])
    )
    out["share_min_8"] = float(np.mean(usable_min >= 8))
    out["share_min_16"] = float(np.mean(usable_min >= 16))
    adj_only = [c for c in out["adjusters"] if c not in bm_cols and c not in covs and
                np.isfinite([(p.noise or {}).get(c, np.nan) for p in usable]).all()]  # fmt: skip
    out["adjuster_only"] = adj_only
    out["adjusters"] = [c for c in out["adjusters"] if c in bm_cols or c in covs or c in adj_only]
    base = np.array([[(p.benchmarks or {})[c] for c in bm_cols] +
                     [(p.noise or {}).get(c, np.nan) for c in covs + adj_only]
                     for p in usable], dtype=float)  # fmt: skip
    split = [_halves(p) for p in usable]
    graph_rel = {}
    if all(h is not None for h in split):
        ga = np.array([_graph(h[0]) for h in split])  # type: ignore[index]
        gb = np.array([_graph(h[1]) for h in split])  # type: ignore[index]
        graph_rel = {c: _split_half(ga[:, i], gb[:, i]) for i, c in enumerate(GRAPH_COLUMNS)}
    blocks: dict[str, dict] = {}
    cands: dict[str, dict] = {}
    for tag, (ranking, distance) in CANDIDATE_RANKINGS.items():
        for agg in AGGREGATIONS:
            cq = np.array([clique_summary([ranking_input(v, ranking, distance) for v in
                                           ([p.z_static.mean(axis=0)] if agg == "static" else list(p.z))])
                           for p in usable])  # fmt: skip
            block = np.hstack([cq, base])
            ok = np.isfinite(block).all(axis=1)
            cols = list(CLIQUE_COLUMNS) + bm_cols + covs + adj_only
            rel: list[float | None] = [None] * len(cols)
            pairs = [h for h in split if h is not None]
            if len(pairs) == len(split):
                halves = [np.array([clique_summary([ranking_input(v, ranking, distance) for v in
                                                    ([h[k].mean(axis=0)] if agg == "static" else list(h[k]))])
                                    for h in pairs]) for k in (0, 1)]  # fmt: skip
                for j in range(len(CLIQUE_COLUMNS)):
                    rel[j] = _split_half(halves[0][:, j], halves[1][:, j])
                for c, v in graph_rel.items():
                    if c in cols:
                        rel[cols.index(c)] = v
            blocks[f"{tag}_{agg}"] = {"n": int(ok.sum()), "columns": cols,
                                      "correlation": _corr(block[ok]).tolist(), "reliability": rel}  # fmt: skip
            for null in NULLS:
                for r in READOUTS:
                    key = f"cand_{tag}_{null}_{agg}_{r}"
                    y = np.array(
                        [float(p.topology[key]) if key in p.topology else np.nan for p in usable]
                    )
                    m = ok & np.isfinite(y)
                    if m.sum() < 5:
                        cands[key] = {"n": int(m.sum())}
                        continue
                    yy, bb = y[m], block[m]
                    sd = float(yy.std(ddof=1))
                    corr = (
                        _corr(np.column_stack([yy, bb]))[0, 1:] if sd > 0 else np.zeros(bb.shape[1])
                    )
                    cands[key] = {"n": int(m.sum()), "mean": float(yy.mean()), "sd": sd,
                                  "share_zero": float(np.mean(yy == 0)),
                                  "quantiles": np.quantile(yy, QUANTILE_LEVELS).tolist(),
                                  "corr_with_block": corr.tolist(), "block": f"{tag}_{agg}"}  # fmt: skip
    out["blocks"], out["candidates"], out["available"] = blocks, cands, True
    return out
