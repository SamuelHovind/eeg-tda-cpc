"""Stage 8 chain check (pipeline v2): plant structure in real Stage 3 windows, recompute the primary
readout, its clique counts and the graph measures, and run the Stage 9 analysis. Development data
only (npz): it needs patient-level files and runs where they are, never on the study data's export.

  rings    a chordless 4-electrode ring (pilot/planted.ring_edges) raised by k x the window's noise SD
           in a share of patients that rises with the outcome group. A loop that clique counts do
           not explain: Stage 9 should find it AND credit it as incremental (if the candidate can see
           rings; the Stage 7 planted test says which can).
  cliques  all six edges among 4 electrodes raised the same way: clustering, triangles, no loop.
           Stage 9 may find a difference in the readout but must NOT credit it as incremental.
  none     nothing planted (the labels of the development data are random by construction).

The readout is recomputed against the candidate's own null kind, as Stage 4 does: for a surrogate
candidate (cand_*_surr_*) the null is built from the patient's (unplanted) Stage 3 surrogates,
pooled for win (at most topology.surrogate_null_vectors) or as patient-mean draws for static
(topology.static_surrogate_draws). Before 2026-12-14 every candidate was scored against the own
null, so a surrogate candidate's chain readout was not the readout Stage 9 uses.

The rings verdict depends on whether the candidate can see a ring at all: Stage 7's planted test
(planted_loops.json in the pilot folder) gives its detection rate at the nearest planted strength.
Below pilot_rules sensitivity.min_detection the rings scenario is reported as "inconclusive", not as
a failure: the chain cannot be expected to find what the readout does not register. `key` runs the
chain for another candidate than the one the decisions name (development data only).

Graph measures (mean dwPLI^2, clustering, path length, efficiency) and clique counts are recomputed
from the planted windows, so the comparators see what was planted; spectral measures are unchanged.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from eegtda.config import Config
from eegtda.pilot.planted import N, _readouts, ring_edges, window_noise_sd
from eegtda.stats.data import CLIQUE_COLUMNS, clique_summary, decision_values, load_analysis_data
from eegtda.stats.report import run_pair
from eegtda.topology import stage as stage4
from eegtda.topology.candidates import CANDIDATE_RANKINGS, candidate_tag, h1_readouts
from eegtda.topology.graph_topology import null_from_ranked, ranking_input

CHAIN_SCENARIOS = ("rings", "cliques", "none")
EDGE = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(*np.triu_indices(N, 1)))}


def clique_edges(rng: np.random.Generator, size: int = 4) -> np.ndarray:
    nodes = np.sort(rng.choice(N, size, replace=False))
    return np.array([EDGE[(int(a), int(b))] for i, a in enumerate(nodes) for b in nodes[i + 1 :]])


KEY_TO_DECISION = {
    "topology_null": {"own": "own", "surr": "surrogate"},
    "topology_aggregation": {"win": "window_mean", "static": "patient_mean"},
    "primary_readout": {"auc": "auc_excess", "maxpers": "max_pers", "bars": "n_bars_above_null"},
}


def parse_key(key: str) -> tuple[str, str, str, str]:
    """'cand_noderes_dist_surr_win_auc' -> ('noderes_dist', 'surr', 'win', 'auc')."""
    if not key.startswith("cand_"):
        raise ValueError(f"not a candidate key: {key!r}")
    parts = key[len("cand_"):].rsplit("_", 3)
    if len(parts) != 4 or parts[0] not in CANDIDATE_RANKINGS:
        raise ValueError(f"not a candidate key: {key!r}")
    tag, null, agg, readout = parts
    for name, part in (("topology_null", null), ("topology_aggregation", agg),
                       ("primary_readout", readout)):  # fmt: skip
        if part not in KEY_TO_DECISION[name]:
            raise ValueError(f"not a candidate key: {key!r} ({part!r})")
    return tag, null, agg, readout


def config_for_key(cfg: Config, key: str) -> Config:
    """cfg whose decisions name `key` as the primary readout (temporary overrides, not written)."""
    import dataclasses

    tag, null, agg, readout = parse_key(key)
    ranking, distance = CANDIDATE_RANKINGS[tag]
    dec = cfg.decisions.override(
        edge_ranking=ranking, residual_terms="node_distance" if distance else "node",
        topology_null=KEY_TO_DECISION["topology_null"][null],
        topology_aggregation=KEY_TO_DECISION["topology_aggregation"][agg],
        primary_readout=KEY_TO_DECISION["primary_readout"][readout])  # fmt: skip
    return dataclasses.replace(cfg, decisions=dec)


def planted_detection(cfg: Config, key: str, strength_sd: float) -> dict[str, Any] | None:
    """Stage 7's planted-ring result for the candidate at the nearest planted strength, with the
    pilot rule's threshold; None if Stage 7 has not been run here."""
    import json

    import yaml

    from eegtda.paths import Paths

    f = Paths.from_config(cfg).pilot_dir / "planted_loops.json"
    if not f.exists():
        return None
    tag, null, agg, _ = parse_key(key)
    entry = (json.loads(f.read_text(encoding="utf-8")).get("candidates") or {}).get(f"{tag}_{null}_{agg}")
    if not entry:
        return None
    k = min(entry["strengths_sd"], key=lambda s: abs(float(s) - strength_sd))
    e = entry["strengths_sd"][k]
    rules_f = cfg.root / "configs" / "pilot_rules.yaml"
    rules = yaml.safe_load(rules_f.read_text(encoding="utf-8")) if rules_f.exists() else {}
    need = float(((rules or {}).get("sensitivity") or {}).get("min_detection", 0.8))
    det = e["detection"]["rate"]
    return {"strength_sd": float(k), "detection": det, "unplanted": e["unplanted"]["rate"],
            "area_shift_in_between_sd": (e.get("area_shift_in_between_sd") or {}).get("mean"),
            "min_detection": need, "sees_rings": bool(det >= need)}  # fmt: skip


def _surrogate_null(inp: Any, agg: str, ranking: str, distance: bool, grid: Any, n_levels: int,
                    cfg: Config, rng: np.random.Generator) -> Any:  # fmt: skip
    """The patient's surrogate null as Stage 4 builds it (topology/candidates.patient_candidates)."""
    surr = inp.surrogates
    if surr is None or surr.ndim != 3 or surr.shape[1] == 0 or not np.isfinite(surr).all():
        return None
    if agg == "win":
        vs = surr.reshape(-1, surr.shape[2])
        cap = cfg.topology.surrogate_null_vectors
        if cap is not None and vs.shape[0] > cap:
            vs = vs[np.sort(rng.choice(vs.shape[0], cap, replace=False))]
    else:
        si = np.arange(surr.shape[0]) if inp.static_idx is None else inp.static_idx
        draws = rng.integers(surr.shape[1], size=(cfg.topology.static_surrogate_draws, si.size))
        vs = surr[si[None, :], draws].mean(axis=1)
    return null_from_ranked([ranking_input(v, ranking, distance) for v in vs], grid, n_levels,
                            ranking, distance, True)  # fmt: skip


def chain_check(cfg: Config, scenario: str, shares: tuple[float, float, float] = (0.1, 0.3, 0.6),
                strength_sd: float = 4.0, subset: str = "discovery", seed: int = 1,
                key: str | None = None) -> dict[str, Any]:  # fmt: skip
    from eegtda.benchmarks.graph_measures import window_graph_measures
    from eegtda.pilot.common import pilot_inputs
    from eegtda.utils.outcome_guard import assert_outcome_access_allowed

    if scenario not in CHAIN_SCENARIOS:
        raise ValueError(f"unknown chain scenario {scenario!r}; choose from {CHAIN_SCENARIOS}")
    assert_outcome_access_allowed("the Stage 8 chain check (development data)")
    if key:
        cfg = config_for_key(cfg, key)
    rng = np.random.default_rng(seed)
    data = load_analysis_data(cfg, subset)
    dec = decision_values(cfg)
    tag = candidate_tag(str(dec["edge_ranking"]), dec["residual_terms"] == "node_distance")
    ranking, distance = CANDIDATE_RANKINGS[tag]
    _, null_kind, agg, readout = parse_key(data.key)
    s = stage4.settings(cfg)
    grid, n_levels = s["grid"], s["n_levels"]
    nulls = stage4._fixed_nulls(
        N, tuple(grid), n_levels, cfg.topology.rank_null_orders, cfg.project.seed
    )
    group = data.group
    vals, cq, graph, planted = [], [], [], np.zeros(data.n, dtype=bool)
    by_id = {inp.patient_id: inp for inp in pilot_inputs(cfg, list(data.ids))}
    for i, pid in enumerate(data.ids):
        inp = by_id.get(pid)
        if inp is None:  # no Stage 4 file: left out below
            vals.append(float("nan"))
            cq.append([float("nan")] * len(CLIQUE_COLUMNS))
            graph.append({})
            continue
        z = inp.z.copy()
        if scenario != "none" and rng.random() < shares[group[i]]:
            edges = ring_edges(rng) if scenario == "rings" else clique_edges(rng)
            z[:, edges] += strength_sd * window_noise_sd(inp)[:, None]
            planted[i] = True
        si = np.arange(len(z)) if inp.static_idx is None else inp.static_idx
        vectors = list(z) if agg == "win" else [z[si].mean(axis=0)]
        if null_kind == "surr":
            sn = _surrogate_null(inp, agg, ranking, distance, grid, n_levels, cfg, rng)
            vals.append(float("nan") if sn is None else float(np.mean(
                [float(h1_readouts(ranking_input(v, ranking, distance), grid, sn)[readout])
                 for v in vectors])))  # fmt: skip
        else:
            vals.append(float(np.mean([float(_readouts(v, tag, grid, n_levels, nulls,
                                                        cfg.topology.perm_null_orders, rng)[readout])
                                       for v in vectors])))  # fmt: skip
        cq.append(clique_summary([ranking_input(v, ranking, distance) for v in vectors]))
        per = [window_graph_measures(row) for row in z]
        graph.append({"bm_mean_dwpli": float(z.mean()),
                      "bm_clustering": float(np.mean([p["clustering"] for p in per])),
                      "bm_log_path_length": float(np.nanmean([p["log_path_length"] for p in per])),
                      "bm_efficiency": float(np.mean([p["efficiency"] for p in per]))})  # fmt: skip
    keep = np.isfinite(np.array(vals))
    d = data.select(keep)
    d.readout = np.array(vals)[keep]
    cq = [row for row, k in zip(cq, keep) if k]
    graph = [g for g, k in zip(graph, keep) if k]
    planted, group = planted[keep], group[keep]
    for j, c in enumerate(CLIQUE_COLUMNS):
        d.comparators[c] = [row[j] for row in cq]
    for c in graph[0] if graph else []:
        if c in d.comparators:
            d.comparators[c] = [g[c] for g in graph]
    res = run_pair(cfg, d, str(cfg.decisions.get("outcome_coding")), None, rng)
    p_t, p_i = res["primary"]["p"], res["incremental"]["p"]
    expect = {"rings": "primary and incremental significant (if the candidate sees rings)",
              "cliques": "incremental NOT significant", "none": "neither significant"}[scenario]  # fmt: skip
    ok: bool | None = {
        "rings": p_t < 0.05 and p_i < 0.05,
        "cliques": p_i >= 0.05,
        "none": p_t >= 0.05 and p_i >= 0.05,
    }[scenario]
    seen = planted_detection(cfg, data.key, strength_sd) if scenario == "rings" else None
    if seen is not None and not seen["sees_rings"] and not ok:
        ok = None
        expect = (f"inconclusive: Stage 7 detects a planted ring in {seen['detection']:.0%} of "
                  f"windows at {seen['strength_sd']:g} SD (rule >= {seen['min_detection']:.0%}), "
                  "so this candidate cannot be expected to find the rings")  # fmt: skip
    return {"scenario": scenario, "key": data.key, "n": int(d.n), "strength_sd": strength_sd,
            "shares_by_group": list(shares),
            "planted_by_group": {g: int(planted[group == k].sum()) for k, g in enumerate(("CPC 1-2", "CPC 3", "CPC 4-5"))},
            "primary": {k: res["primary"][k] for k in ("estimate", "ci", "p")},
            "incremental": {"p": p_i, "odds_ratio_per_sd": res["incremental"]["odds_ratio_per_sd"]},
            "expected": expect, "as_expected": ok if ok is None else bool(ok),
            "stage7_planted": seen}  # fmt: skip
