"""Decision `edge_ranking`: electrode-level fit, node_residual ranking, its null, Stage 7 outputs and
the pilot gate (pilot/electrode_strength.py)."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from eegtda.paths import Paths
from eegtda.pilot import electrode_strength as es
from eegtda.topology import graph_topology as gt
from eegtda.topology import stage as stage7

N, E = 19, 171
IU = np.triu_indices(N, 1)
GRID = np.linspace(0.01, 1.0, 100)


def _node(a: np.ndarray) -> np.ndarray:
    return a[IU[0]] + a[IU[1]]


@pytest.fixture(scope="module")
def nulls():
    return {r: gt.rank_null(N, GRID, 3, n_orders=300, seed=1, ranking=r) for r in gt.EDGE_RANKINGS}


def test_node_fit_recovers_levels_and_chance_r2():
    a = np.random.default_rng(0).normal(size=N)
    levels, resid, r2 = gt.node_fit(_node(a))
    np.testing.assert_allclose(levels, a, atol=1e-10)
    assert np.abs(resid).max() < 1e-10 and r2 == pytest.approx(1.0)
    rng = np.random.default_rng(1)
    r2s = [gt.node_fit(rng.normal(size=E))[2] for _ in range(400)]
    assert np.mean(r2s) == pytest.approx(gt.node_r2_chance(N), abs=0.004)
    assert gt.node_r2_chance(N) == pytest.approx(18 / 170)


def test_node_residual_ranking_is_rank_based_and_removes_levels():
    rng = np.random.default_rng(2)
    z = rng.normal(size=E)
    r = gt.ranking_input(z, "node_residual")
    np.testing.assert_allclose(
        gt.ranking_input(np.exp(3 * z), "node_residual"), r
    )  # monotone-invariant
    levels, _, _ = gt.node_fit(r)
    assert np.abs(levels).max() < 1e-10  # nothing left to explain by electrode levels
    np.testing.assert_array_equal(gt.ranking_input(z, "raw"), z)
    with pytest.raises(ValueError):
        gt.ranking_input(z, "nope")


def test_electrode_strength_biases_raw_ranking_but_not_node_residual(nulls):
    rng = np.random.default_rng(3)
    auc = {"raw": [], "node_residual": []}
    for _ in range(60):
        z = rng.normal(size=E) + _node(rng.normal(size=N))  # electrode levels dominate
        for r in gt.EDGE_RANKINGS:
            auc[r].append(float(gt.window_readouts(z, GRID, 3, nulls[r])["auc_excess_h1"]))
    assert np.mean(auc["raw"]) < -1.5  # threshold-like graphs: far fewer loops than random
    assert abs(np.mean(auc["node_residual"])) < 0.25  # null-calibrated after removing the levels
    iid = [
        float(
            gt.window_readouts(rng.standard_t(3, E), GRID, 3, nulls["node_residual"])[
                "auc_excess_h1"
            ]
        )
        for _ in range(60)
    ]
    assert abs(np.mean(iid)) < 0.25  # heavy-tailed noise: still calibrated (normal scores)


def test_node_residual_null_differs_from_random_order(nulls):
    raw, res = nulls["raw"], nulls["node_residual"]
    assert res.ranking == "node_residual" and raw.ranking == "raw"
    assert (
        res.curves["betti_h1"].max() > raw.curves["betti_h1"].max() + 1
    )  # residuals have more loops


def test_check_null_adds_the_other_ranking(nulls):
    z = np.random.default_rng(4).normal(size=E)
    out = gt.window_readouts(z, GRID, 3, nulls["node_residual"], check_null=nulls["raw"])
    for k in ("betti_h1_norm_rawrank", "betti_h1_norm_excess_rawrank", "auc_excess_h1_rawrank",
              "max_pers_h1_rawrank", "n_bars_above_null_rawrank", "node_r2", "node_sd"):  # fmt: skip
        assert k in out
    alone = gt.window_readouts(z, GRID, 3, nulls["raw"])
    assert float(out["auc_excess_h1_rawrank"]) == pytest.approx(float(alone["auc_excess_h1"]))
    with pytest.raises(ValueError):
        gt.window_readouts(z, GRID, 3, nulls["raw"], check_null=nulls["raw"])


def test_stage7_stores_both_rankings_and_the_pilot_gate_reads_them(
    cfg_pilot, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        stage7,
        "_null",
        lambda *a: gt.rank_null(N, np.array(a[1]), a[2], n_orders=100, seed=1, ranking=a[5]),
    )
    root = tmp_path / "proj"
    (root / "configs").mkdir(parents=True)
    c = dataclasses.replace(
        cfg_pilot, root=root, decisions=cfg_pilot.decisions.override(analysis_minutes=2)
    )
    paths = Paths.from_config(c)
    rng = np.random.default_rng(5)
    ids = [f"P{i}" for i in range(8)]
    for k, pid in enumerate(ids):
        spread = 0.2 * k  # patients differ in electrode-strength spread only
        z = np.stack(
            [
                0.02 * rng.normal(size=E) + 0.02 * _node(spread * rng.normal(size=N))
                for _ in range(4)
            ]
        )
        res = stage7.topology_for_patient(c, pid, {"z_theta_alpha": z})
        assert str(res["edge_ranking"]) == "node_residual"  # the proposed value
        assert "scalar_auc_excess_h1_rawrank" in res and "betti_h1_norm_excess_rawrank" in res
        paths.topology(pid).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(paths.topology(pid), **res)
    report = es.electrode_strength_report(c, ids)
    assert report["n_patients"] == 8 and report["edge_ranking_in_stage7"] == "node_residual"
    assert report["node_r2"]["q75"] > report["node_r2_chance"]
    assert report["spearman_node_sd_vs_auc_raw"] < -0.5  # the bias, across patients
    assert abs(report["spearman_node_sd_vs_auc_node_residual"]) < abs(
        report["spearman_node_sd_vs_auc_raw"]
    )
    json.dumps(report)  # serialisable, aggregates only
