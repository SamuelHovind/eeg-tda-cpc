"""Stage 4 candidate readouts (topology/candidates.py): rankings, the residual_perm and surrogate
nulls, aggregations, keys, and the decision -> primary key mapping."""

from __future__ import annotations

import numpy as np
import pytest

from eegtda.topology import candidates as c
from eegtda.topology import graph_topology as gt

N, E = 19, 171
IU = np.triu_indices(N, 1)
GRID = np.linspace(0.01, 1.0, 100)
RING = [0, 5, 10, 15]


def _node(a: np.ndarray) -> np.ndarray:
    return a[IU[0]] + a[IU[1]]


def _edge(i: int, j: int) -> int:
    i, j = min(i, j), max(i, j)
    return int(np.flatnonzero((IU[0] == i) & (IU[1] == j))[0])


RING_EDGES = [_edge(RING[k], RING[(k + 1) % 4]) for k in range(4)]


@pytest.fixture(scope="module")
def nulls():
    return c.fixed_nulls(N, GRID, 3, 300, 1)


def _window(tag, z, nulls, rng, n_perm=60):
    ranking, distance = c.CANDIDATE_RANKINGS[tag]
    null = (
        gt.perm_null(z, GRID, 3, n_perm, rng, distance, h1_only=True)
        if ranking == "residual_perm"
        else nulls[tag]
    )
    return c.h1_readouts(gt.ranking_input(z, ranking, distance), GRID, null)


def test_distance_term_removes_scalp_distance_structure():
    d = np.linalg.norm(gt.SCALP_XY[IU[0]] - gt.SCALP_XY[IU[1]], axis=1)
    z = -2 * d / d.std() + np.random.default_rng(0).normal(size=E)  # coupling falls with distance
    assert np.corrcoef(gt.residual(z), d)[0, 1] < -0.5
    assert abs(np.corrcoef(gt.residual(z, distance=True), d)[0, 1]) < 0.25
    with pytest.raises(ValueError, match="10-20"):
        gt.residual(np.zeros(10 * 9 // 2), distance=True)


def test_residperm_own_null_is_calibrated_on_skewed_noise_with_electrode_levels(nulls):
    rng = np.random.default_rng(1)
    auc = {"raw": [], "residperm": []}
    bars = []
    for _ in range(60):
        z = rng.gamma(1.0, 1.0, size=E) + 0.5 * _node(rng.normal(size=N))  # dwPLI²-like skew
        for tag in auc:
            out = _window(tag, z, nulls, rng)
            auc[tag].append(float(out["auc"]))
            if tag == "residperm":
                bars.append(float(out["bars"]) > 0)
    assert np.mean(auc["raw"]) < -0.8  # raw ranking: electrode levels look like structure
    assert abs(np.mean(auc["residperm"])) < 0.2
    assert np.mean(bars) < 0.17  # about 5-8 % expected; 60 windows


def test_residperm_finds_a_planted_ring_more_often_than_raw(nulls):
    rng = np.random.default_rng(2)
    hit = {"raw": [], "residperm": []}
    for _ in range(40):
        z = rng.normal(size=E) + 0.5 * _node(rng.normal(size=N))
        z[RING_EDGES] += 6.0  # a chordless 4-cycle of strong edges
        for tag in hit:
            hit[tag].append(float(_window(tag, z, nulls, rng)["bars"]) > 0)
    assert np.mean(hit["residperm"]) > np.mean(hit["raw"]) + 0.2


def _patient(rng, w=4, s=10, levels=1.0):
    """Windows and surrogates drawn from the same noise (electrode levels fixed per patient)."""
    lv = _node(levels * rng.normal(size=N))
    z = rng.gamma(1.0, 1.0, size=(w, E)) + lv
    surr = rng.gamma(1.0, 1.0, size=(w, s, E)) + lv
    halves = np.stack([z + rng.normal(0, 0.1, (w, E)), z + rng.normal(0, 0.1, (w, E))], axis=1)
    return z, halves, surr


def test_surrogate_null_absorbs_noise_the_own_null_calls_structure(nulls):
    rng = np.random.default_rng(3)
    own, surr, static = [], [], []
    for _ in range(6):
        z, halves, s = _patient(rng)
        out = c.patient_candidates(z, GRID, 3, nulls, rng, 20, halves, s, n_static_draws=40)
        own.append(float(out["cand_raw_own_win_auc"]))
        surr.append(float(out["cand_raw_surr_win_auc"]))
        static.append(float(out["cand_raw_surr_static_auc"]))
    assert np.mean(own) < -1.0  # electrode levels against a random-order null
    assert abs(np.mean(surr)) < 0.35  # the surrogates carry the same levels
    assert abs(np.mean(static)) < 0.5


def test_candidate_keys_shapes_and_missing_surrogates(nulls):
    rng = np.random.default_rng(4)
    z, halves, s = _patient(rng, w=3, s=4)
    out = c.patient_candidates(z, GRID, 3, nulls, rng, 10, halves, s, n_static_draws=10)
    assert bool(out["cand_has_surrogates"])
    for tag in c.CANDIDATE_RANKINGS:
        for null in c.NULLS:
            for agg in c.AGGREGATIONS:
                assert out[f"cand_{tag}_{null}_{agg}_excess"].shape == (GRID.size,)
                for r in c.READOUTS:
                    assert out[f"cand_{tag}_{null}_{agg}_{r}"].shape == ()
                    assert np.isfinite(out[f"cand_{tag}_{null}_{agg}_{r}"])
            for r in c.READOUTS:
                assert out[f"cand_{tag}_{null}_win_{r}_windows"].shape == (3,)
                for h in ("h1", "h2"):
                    assert np.isfinite(out[f"cand_{tag}_{null}_static_{r}_{h}"])
    # win aggregation is the mean of the per-window values
    assert float(out["cand_noderes_own_win_maxpers"]) == pytest.approx(
        out["cand_noderes_own_win_maxpers_windows"].mean()
    )
    for missing in (None, np.full((3, 4, E), np.nan), np.zeros((3, 0, E))):
        o = c.patient_candidates(z, GRID, 3, nulls, rng, 10, None, missing, n_static_draws=10)
        assert set(o) == set(out)
        assert not bool(o["cand_has_surrogates"])
        assert np.isnan(o["cand_raw_surr_win_auc"]) and np.isnan(o["cand_raw_surr_static_bars"])
        assert np.isfinite(o["cand_raw_own_win_auc"])
        assert np.isnan(o["cand_raw_own_static_auc_h1"])  # no halves
    with pytest.raises(ValueError, match="surrogates must have shape"):
        c.patient_candidates(z, GRID, 3, nulls, rng, 10, None, s[:2], n_static_draws=10)


def test_candidates_are_deterministic_given_the_rng(nulls):
    z, halves, s = _patient(np.random.default_rng(5), w=2, s=3)
    a, b = (
        c.patient_candidates(z, GRID, 3, nulls, np.random.default_rng(9), 10, halves, s, 10)
        for _ in range(2)
    )
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_primary_key_follows_the_decisions():
    d = {
        "edge_ranking": "node_residual",
        "residual_terms": "node",
        "topology_null": "own",
        "topology_aggregation": "window_mean",
        "primary_readout": "auc_excess",
    }
    assert c.primary_key(d) == "cand_noderes_own_win_auc"
    d.update(edge_ranking="residual_perm", residual_terms="node_distance", topology_null="surrogate",
             topology_aggregation="patient_mean", primary_readout="n_bars_above_null")  # fmt: skip
    assert c.primary_key(d) == "cand_residperm_dist_surr_static_bars"
    d.update(edge_ranking="raw")
    with pytest.raises(ValueError, match="no candidate"):
        c.primary_key(d)  # raw has no distance variant
    assert {c.candidate_tag(*v) for v in c.CANDIDATE_RANKINGS.values()} == set(c.CANDIDATE_RANKINGS)


def test_decisions_yaml_options_map_to_candidate_keys(cfg_pilot):
    for name, mapping in c.DECISION_TO_KEY.items():
        assert set(cfg_pilot.decisions.options(name)) == set(mapping), name
    assert c.primary_key(
        {k: cfg_pilot.decisions.get(k) for k in
         ("edge_ranking", "residual_terms", "topology_null", "topology_aggregation", "primary_readout")}
    ).startswith("cand_")  # fmt: skip
