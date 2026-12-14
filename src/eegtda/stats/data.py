"""The Stage 9 patient table (pipeline v2): one row per patient, the patient is the unit of inference.

Read from the secure-side outputs of the earlier stages:
  Stage 0  outcomes (CPC at discharge; guarded), patients (sex), recordings (layout_id), split
  Stage 3  the selected windows' edge vectors (z_{band}), for the clique counts
  Stage 4  the primary candidate `candidates.primary_key(decisions)`, its two sibling readouts and
           its excess Betti-1 curve; `selected_window_id`
  Stage 5  window-to-window variability (secondary)
  Stage 6  bm_ classical measures, nu_ nuisance covariates

Columns built here:
  covariates   the decision `covariate_set` (sex dummy-coded; nu_ columns from Stage 6)
  comparators  every bm_ column plus three clique-count summaries of the same ranked edge vector the
               readout uses (mean triangle count and mean 4-clique count over the redundancy
               densities, and the Betti-0 area: pilot/redundancy.py). On a rank filtration the
               Betti-1 area is largely fixed by these counts (Euler-Poincare), so a readout only
               counts as new if it adds to them.
  group        CPC 1-2 / 3 / 4-5 -> 0 / 1 / 2
  adjusters    signal-quality terms for the incremental model's M0 (stats.snr_adjusters, default
               nu_edge_reliability and bm_amplitude) as restricted cubic splines (stats/splines.py,
               stats.spline_knots); a bm_ column's linear term is already a comparator, so only its
               non-linear terms are added. Knots from this subset's own values (no outcome used).
  fixed        window-mean primary readout over the fixed analysis_minutes subset of windows
               (Stage 4 static_window_id) instead of all usable windows: sensitivity analysis
  capped       the primary readout with the patient's edge-profile reliability capped at decision
               matching_reliability_target (topology/matching.py; one-sided noise matching, nobody
               excluded), for the Stage 9 sensitivity analysis; None if the target is not available
               or stats.matching_draws is 0

Patients without a CPC, a Stage 4 readout, a Stage 6 row, or with a non-finite readout, covariate
or comparator are dropped and counted (`meta`); nothing is dropped silently. No identifier leaves
this module except inside `AnalysisData.ids`, which is never written to results.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.stats.outcome import _MAPS
from eegtda.stats.splines import rcs_basis, rcs_knots
from eegtda.topology.candidates import CANDIDATE_RANKINGS, READOUTS, candidate_tag, primary_key
from eegtda.topology.matching import capped_readout
from eegtda.utils.seeds import make_rng

GROUP_OF_CPC = _MAPS["grouped_3"]
GROUP_NAMES = ("CPC 1-2", "CPC 3", "CPC 4-5")
CLIQUE_COLUMNS = ("cq_triangles", "cq_4cliques", "cq_beta0_area")


@dataclass
class AnalysisData:
    ids: np.ndarray  # internal only
    cpc: np.ndarray  # (n,) int 1-5
    readout: np.ndarray  # (n,) the primary candidate
    siblings: dict[str, np.ndarray]  # the candidate's other readouts
    covariates: pd.DataFrame  # (n, q) numeric
    comparators: pd.DataFrame  # (n, c) numeric: bm_ + clique counts
    nuisance: pd.DataFrame  # (n, all nu_ columns), for sensitivities
    suppression: np.ndarray  # (n,) bm_suppression
    strata: np.ndarray  # (n,) permutation strata
    curves: np.ndarray  # (n, G) excess Betti-1 curve of the candidate
    grid: np.ndarray  # (G,)
    variability: pd.DataFrame | None  # (n, k) Stage 5 sd_ readouts, if every patient has them
    key: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    adjusters: pd.DataFrame = field(default_factory=pd.DataFrame)  # (n, a) spline terms for M0
    capped: np.ndarray | None = None  # (n,) reliability-capped primary readout
    fixed: np.ndarray | None = None  # (n,) window-mean readout over the fixed analysis_minutes subset

    @property
    def n(self) -> int:
        return int(self.ids.size)

    @property
    def group(self) -> np.ndarray:
        return np.array([GROUP_OF_CPC[int(c)] for c in self.cpc], dtype=int)

    def select(self, mask: np.ndarray) -> AnalysisData:
        m = np.asarray(mask, dtype=bool)
        return AnalysisData(
            ids=self.ids[m], cpc=self.cpc[m], readout=self.readout[m],
            siblings={k: v[m] for k, v in self.siblings.items()},
            covariates=self.covariates.loc[m].reset_index(drop=True),
            comparators=self.comparators.loc[m].reset_index(drop=True),
            nuisance=self.nuisance.loc[m].reset_index(drop=True),
            suppression=self.suppression[m], strata=self.strata[m], curves=self.curves[m],
            grid=self.grid,
            variability=None if self.variability is None
            else self.variability.loc[m].reset_index(drop=True),
            adjusters=self.adjusters.loc[m].reset_index(drop=True) if self.adjusters.shape[1]
            else pd.DataFrame(index=range(int(m.sum()))),
            capped=None if self.capped is None else self.capped[m],
            fixed=None if self.fixed is None else self.fixed[m],
            key=self.key, meta=dict(self.meta))  # fmt: skip

    def with_readout(self, values: np.ndarray, key: str) -> AnalysisData:
        """The same patients with another readout (an alternative run); rows with NaN dropped."""
        d = self.select(np.ones(self.n, dtype=bool))
        d.readout, d.key = np.asarray(values, dtype=float), key
        return d.select(np.isfinite(d.readout))


def make_strata(columns: pd.DataFrame, min_size: int) -> np.ndarray:
    """One label per patient from the joint levels of `columns`; strata with fewer than `min_size`
    patients are pooled, so permutations within strata stay informative."""
    if columns.shape[1] == 0:
        return np.zeros(len(columns), dtype=object)
    labels = columns.astype(str).agg("|".join, axis=1).to_numpy(dtype=object)
    counts = pd.Series(labels).value_counts()
    small = set(counts.index[counts < min_size])
    return np.array(["pooled" if lab in small else lab for lab in labels], dtype=object)


def clique_summary(ranked_vectors: list[np.ndarray]) -> np.ndarray:
    """(triangles, 4-cliques, Betti-0 area): mean over the redundancy densities, then over vectors."""
    from eegtda.pilot.redundancy import DENSITIES, clique_features

    g = DENSITIES.size
    rows = [clique_features(v) for v in ranked_vectors]
    f = np.array([[r[:g].mean(), r[g : 2 * g].mean(), r[-1]] for r in rows])
    return f.mean(axis=0)


DECISIONS = ("edge_ranking", "residual_terms", "topology_null", "topology_aggregation",
             "primary_readout", "band", "covariate_set", "landscape_grid")  # fmt: skip


def decision_values(cfg: Config) -> dict[str, Any]:
    return {n: cfg.decisions.get(n) for n in DECISIONS}


def _topology_file(cfg: Config, pid: str, topology_dir: Path | None) -> Path:
    return (
        (Path(topology_dir) / f"{pid}.npz")
        if topology_dir
        else Paths.from_config(cfg).topology(pid)
    )


def readouts_from(cfg: Config, ids: list[str], topology_dir: Path | None) -> np.ndarray:
    """The primary readout of `ids` from another run's Stage 4 folder (NaN where missing)."""
    key = primary_key(decision_values(cfg))
    out = np.full(len(ids), np.nan)
    for i, pid in enumerate(ids):
        f = _topology_file(cfg, pid, topology_dir)
        if f.exists():
            with np.load(f) as t:
                if key in t.files:
                    out[i] = float(t[key])
    return out


def _matching_setup(cfg: Config, meta: dict[str, Any]) -> dict[str, Any] | None:
    """Settings of the reliability-capped readout, or None (recorded in meta) if it is off."""
    from eegtda.decisions import DecisionNotLocked
    from eegtda.topology.candidates import fixed_nulls
    from eegtda.topology.stage import settings

    if int(cfg.stats.matching_draws) <= 0:
        meta["matching"] = "off (stats.matching_draws = 0)"
        return None
    try:
        target = float(cfg.decisions.get("matching_reliability_target"))
    except (KeyError, DecisionNotLocked):
        meta["matching"] = "off (decision matching_reliability_target not available)"
        return None
    s = settings(cfg)
    grid, n_levels = np.asarray(s["grid"], dtype=float), int(s["n_levels"])
    n = 19
    meta["matching"] = {"target_reliability": target, "draws": int(cfg.stats.matching_draws)}
    return {"target": target, "grid": grid, "n_levels": n_levels,
            "nulls": fixed_nulls(n, grid, n_levels, cfg.topology.rank_null_orders, cfg.project.seed),
            "draws": int(cfg.stats.matching_draws), "n_perm": int(cfg.stats.matching_perm_orders),
            "null_vectors": int(cfg.stats.matching_null_vectors)}  # fmt: skip


def _adjusters(cfg: Config, table: pd.DataFrame, in_model: set[str],
               meta: dict[str, Any]) -> pd.DataFrame:  # fmt: skip
    """Restricted cubic spline terms of stats.snr_adjusters (linear term left out for a column
    that is already a covariate or comparator)."""
    out = pd.DataFrame(index=range(len(table)))
    for c in list(cfg.stats.snr_adjusters or []):
        if c not in table.columns:
            meta.setdefault("adjusters_missing", []).append(c)
            continue
        x = table[c].to_numpy(dtype=float)
        knots = rcs_knots(x, int(cfg.stats.spline_knots))
        linear = c not in in_model
        basis = rcs_basis(x, knots, include_linear=linear)
        for j in range(basis.shape[1]):  # rcs0 = the linear term, rcs1.. the non-linear ones
            out[f"{c}_rcs{j + (0 if linear else 1)}"] = basis[:, j]
        meta.setdefault("adjuster_knots", {})[c] = knots.tolist()
    return out


def load_analysis_data(cfg: Config, subset: str) -> AnalysisData:
    """The patient table for `subset` ('discovery' | 'confirmation' | 'all'). Reads outcomes."""
    from eegtda.cohort.metadata import index_recordings, load_outcomes, load_patients
    from eegtda.cohort.split import load_patient_ids
    from eegtda.topology.graph_topology import ranking_input
    from eegtda.topology.landscapes import make_grid
    from eegtda.utils.outcome_guard import assert_outcome_access_allowed

    assert_outcome_access_allowed("the Stage 9 analysis table")
    paths = Paths.from_config(cfg)
    dec = decision_values(cfg)
    key = primary_key(dec)
    prefix, readout_name = key.rsplit("_", 1)
    tag = candidate_tag(str(dec["edge_ranking"]), dec["residual_terms"] == "node_distance")
    ranking, distance = CANDIDATE_RANKINGS[tag]
    agg = prefix.rsplit("_", 1)[1]
    band = str(dec["band"])
    ids = list(load_patient_ids(cfg, subset))  # type: ignore[arg-type]
    meta: dict[str, Any] = {"subset": subset, "primary_key": key, "n_requested": len(ids)}
    matching = _matching_setup(cfg, meta)

    outcomes = load_outcomes(cfg).set_index("patient_id")["cpc"]
    ids_cpc = [i for i in ids if i in outcomes.index and pd.notna(outcomes[i])]
    meta["n_without_cpc"] = len(ids) - len(ids_cpc)

    rows: list[dict[str, Any]] = []
    curves, siblings_rows, n_no_topo, n_no_stage6 = [], [], 0, 0
    for pid in ids_cpc:
        tf, bf = paths.topology(pid), paths.patient_benchmarks(pid)
        if not tf.exists():
            n_no_topo += 1
            continue
        if not bf.exists():
            n_no_stage6 += 1
            continue
        with np.load(tf) as t:
            if key not in t.files:
                raise ValueError(f"Stage 4 output lacks {key}: rerun Stage 4 with this version")
            val = float(t[key])
            sib = {r: float(t[f"{prefix}_{r}"]) for r in READOUTS if r != readout_name}
            curve = np.asarray(t[f"{prefix}_excess"], dtype=float)
            selected = np.asarray(t["selected_window_id"], dtype=np.int64)
            static_ids = (np.asarray(t["static_window_id"], dtype=np.int64)
                          if "static_window_id" in t.files else selected)  # fmt: skip
            fixed = math.nan  # window-mean over the fixed (static) subset: sensitivity analysis
            per_win = f"{prefix}_{readout_name}_windows"
            if agg == "win" and per_win in t.files:
                at = {int(w): i for i, w in enumerate(selected)}
                pw = np.asarray(t[per_win], dtype=float)
                fixed = float(np.mean([pw[at[int(w)]] for w in static_ids if int(w) in at]))
        with np.load(paths.connectivity(pid)) as c:
            wid = np.asarray(c["window_id"], dtype=np.int64)
            pos = {int(w): i for i, w in enumerate(wid)}
            # the windows behind the key: all selected (window mean) or the fixed subset (static)
            sel = [pos[int(w)] for w in (static_ids if agg == "static" else selected)]
            z = np.asarray(c[f"z_{band}"], dtype=float)[sel]
            capped = math.nan
            if matching is not None and f"z_{band}_halves" in c.files:
                surr = (np.asarray(c[f"surrogates_{band}"], dtype=float)[sel]
                        if f"surrogates_{band}" in c.files else None)  # fmt: skip
                capped = capped_readout(
                    z, np.asarray(c[f"z_{band}_halves"], dtype=float)[sel], key,
                    matching["target"], matching["grid"], matching["n_levels"],
                    matching["nulls"], make_rng(cfg.project.seed, "stage9", pid, "matching"),
                    draws=matching["draws"], n_perm=matching["n_perm"], surrogates=surr,
                    max_null_vectors=matching["null_vectors"])["value"]  # fmt: skip
        vectors = [z.mean(axis=0)] if agg == "static" else list(z)
        cq = clique_summary([ranking_input(v, ranking, distance) for v in vectors])
        bm = pd.read_parquet(bf).iloc[0]
        row = {"pid": pid, "readout": val, "capped": capped, "fixed": fixed,
               **dict(zip(CLIQUE_COLUMNS, cq))}
        row.update({str(k): float(bm[k]) for k in bm.index if str(k).startswith(("bm_", "nu_"))})
        rows.append(row)
        curves.append(curve)
        siblings_rows.append(sib)
    meta["n_without_topology"] = n_no_topo
    meta["n_without_stage6"] = n_no_stage6
    if not rows:
        raise ValueError(f"no {subset} patient has a CPC, a Stage 4 readout and a Stage 6 row")
    table = pd.DataFrame(rows)
    patients = load_patients(cfg).set_index("patient_id").reindex(table["pid"])

    wanted = list(dec["covariate_set"])
    cov = pd.DataFrame(index=range(len(table)))
    for c in wanted:
        if c in table.columns:
            cov[c] = table[c].to_numpy(dtype=float)
        elif c in patients.columns:
            dummies = pd.get_dummies(
                patients[c].astype("string"), prefix=c, drop_first=True, dtype=float
            )
            for d in dummies.columns:
                cov[d] = dummies[d].to_numpy()
        else:
            meta.setdefault("covariates_missing", []).append(c)
    bm_cols = sorted(c for c in table.columns if c.startswith("bm_"))
    comp = table[bm_cols + list(CLIQUE_COLUMNS)].astype(float).reset_index(drop=True)
    nu = (
        table[[c for c in table.columns if c.startswith("nu_")]]
        .astype(float)
        .reset_index(drop=True)
    )

    adj = _adjusters(cfg, table, set(cov.columns) | set(comp.columns), meta)
    ok = np.isfinite(table["readout"].to_numpy(dtype=float))
    ok &= np.isfinite(cov.to_numpy(dtype=float)).all(axis=1) if cov.shape[1] else True
    ok &= np.isfinite(comp.to_numpy(dtype=float)).all(axis=1)
    ok &= np.isfinite(adj.to_numpy(dtype=float)).all(axis=1) if adj.shape[1] else True
    meta["n_incomplete"] = int((~ok).sum())

    rec = index_recordings(cfg)
    rec = rec[rec["analysed"]].sort_values(["patient_id", "file_order"])
    layout = rec.groupby("patient_id")["layout_id"].first().reindex(table["pid"]).to_numpy()
    strata_src = pd.DataFrame(index=range(len(table)))
    for col in cfg.stats.strata:
        if col == "layout_id":
            strata_src[col] = layout
        elif col in patients.columns:
            strata_src[col] = patients[col].to_numpy()

    var = None
    frames = [paths.temporal(p) for p in table["pid"]]
    if all(f.exists() for f in frames):
        v = pd.concat([pd.read_parquet(f).iloc[[0]] for f in frames], ignore_index=True)
        var = v[[c for c in v.columns if c.startswith("sd_") and not c.startswith("sd_raw_")]]

    data = AnalysisData(
        ids=table["pid"].to_numpy(dtype=object),
        cpc=outcomes.reindex(table["pid"]).to_numpy(dtype=float).astype(int),
        readout=table["readout"].to_numpy(dtype=float),
        siblings={r: np.array([s[r] for s in siblings_rows]) for r in siblings_rows[0]},
        covariates=cov.astype(float), comparators=comp, nuisance=nu,
        suppression=table["bm_suppression"].to_numpy(dtype=float) if "bm_suppression" in table
        else np.full(len(table), np.nan),
        strata=make_strata(strata_src, cfg.stats.min_stratum_size),
        curves=np.array(curves), grid=make_grid(dec["landscape_grid"]), variability=var,
        key=key, meta=meta, adjusters=adj,
        capped=None if matching is None else table["capped"].to_numpy(dtype=float),
        fixed=table["fixed"].to_numpy(dtype=float) if agg == "win" else None)  # fmt: skip
    return data.select(ok)
