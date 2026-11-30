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
from eegtda.topology.candidates import CANDIDATE_RANKINGS, candidate_tag
from eegtda.topology.graph_topology import ranking_input

CHAIN_SCENARIOS = ("rings", "cliques", "none")
EDGE = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(*np.triu_indices(N, 1)))}


def clique_edges(rng: np.random.Generator, size: int = 4) -> np.ndarray:
    nodes = np.sort(rng.choice(N, size, replace=False))
    return np.array([EDGE[(int(a), int(b))] for i, a in enumerate(nodes) for b in nodes[i + 1 :]])


def chain_check(cfg: Config, scenario: str, shares: tuple[float, float, float] = (0.1, 0.3, 0.6),
                strength_sd: float = 4.0, subset: str = "discovery", seed: int = 1) -> dict[str, Any]:  # fmt: skip
    from eegtda.benchmarks.graph_measures import window_graph_measures
    from eegtda.pilot.common import pilot_inputs
    from eegtda.utils.outcome_guard import assert_outcome_access_allowed

    if scenario not in CHAIN_SCENARIOS:
        raise ValueError(f"unknown chain scenario {scenario!r}; choose from {CHAIN_SCENARIOS}")
    assert_outcome_access_allowed("the Stage 8 chain check (development data)")
    rng = np.random.default_rng(seed)
    data = load_analysis_data(cfg, subset)
    dec = decision_values(cfg)
    tag = candidate_tag(str(dec["edge_ranking"]), dec["residual_terms"] == "node_distance")
    ranking, distance = CANDIDATE_RANKINGS[tag]
    prefix, readout = data.key.rsplit("_", 1)
    agg = prefix.rsplit("_", 1)[1]
    s = stage4.settings(cfg)
    grid, n_levels = s["grid"], s["n_levels"]
    nulls = stage4._fixed_nulls(
        N, tuple(grid), n_levels, cfg.topology.rank_null_orders, cfg.project.seed
    )
    group = data.group
    vals, cq, graph, planted = [], [], [], np.zeros(data.n, dtype=bool)
    for i, inp in enumerate(pilot_inputs(cfg, list(data.ids))):
        z = inp.z.copy()
        if scenario != "none" and rng.random() < shares[group[i]]:
            edges = ring_edges(rng) if scenario == "rings" else clique_edges(rng)
            z[:, edges] += strength_sd * window_noise_sd(inp)[:, None]
            planted[i] = True
        vectors = [z.mean(axis=0)] if agg == "static" else list(z)
        vals.append(float(np.mean([float(_readouts(v, tag, grid, n_levels, nulls,
                                                    cfg.topology.perm_null_orders, rng)[readout])
                                   for v in vectors])))  # fmt: skip
        cq.append(clique_summary([ranking_input(v, ranking, distance) for v in vectors]))
        per = [window_graph_measures(row) for row in z]
        graph.append({"bm_mean_dwpli": float(z.mean()),
                      "bm_clustering": float(np.mean([p["clustering"] for p in per])),
                      "bm_log_path_length": float(np.nanmean([p["log_path_length"] for p in per])),
                      "bm_efficiency": float(np.mean([p["efficiency"] for p in per]))})  # fmt: skip
    d = data.select(np.ones(data.n, dtype=bool))
    d.readout = np.array(vals)
    for j, c in enumerate(CLIQUE_COLUMNS):
        d.comparators[c] = [row[j] for row in cq]
    for c in graph[0]:
        if c in d.comparators:
            d.comparators[c] = [g[c] for g in graph]
    res = run_pair(cfg, d, str(cfg.decisions.get("outcome_coding")), None, rng)
    p_t, p_i = res["primary"]["p"], res["incremental"]["p"]
    expect = {"rings": "primary and incremental significant (if the candidate sees rings)",
              "cliques": "incremental NOT significant", "none": "neither significant"}[scenario]  # fmt: skip
    ok = {
        "rings": p_t < 0.05 and p_i < 0.05,
        "cliques": p_i >= 0.05,
        "none": p_t >= 0.05 and p_i >= 0.05,
    }[scenario]
    return {"scenario": scenario, "key": data.key, "n": int(d.n), "strength_sd": strength_sd,
            "shares_by_group": list(shares),
            "planted_by_group": {g: int(planted[group == k].sum()) for k, g in enumerate(("CPC 1-2", "CPC 3", "CPC 4-5"))},
            "primary": {k: res["primary"][k] for k in ("estimate", "ci", "p")},
            "incremental": {"p": p_i, "odds_ratio_per_sd": res["incremental"]["odds_ratio_per_sd"]},
            "expected": expect, "as_expected": bool(ok)}  # fmt: skip
