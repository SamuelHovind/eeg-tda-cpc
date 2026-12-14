"""Stage 7 pilot tests (pilot/measurability.py, pilot/reliability.py, pilot/stage.py): known answers
on synthetic inputs, and one end-to-end run on the synthetic pipeline dataset."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from eegtda.benchmarks import stage as stage6
from eegtda.connectivity import stage as stage3
from eegtda.paths import Paths
from eegtda.pilot import redundancy as red
from eegtda.pilot import stage as stage7
from eegtda.pilot.common import PatientInputs
from eegtda.pilot.measurability import (
    amp_band,
    background_rule_check,
    geometry,
    signal_above_noise,
    signal_vs_surrogates,
)
from eegtda.pilot.planted import planted_report, ring_edges
from eegtda.pilot.reliability import candidate_reliability, loop_presence
from eegtda.topology import stage as stage4
from eegtda.topology.graph_topology import SCALP_XY

from .test_stage3 import _cfg, _dataset

N, E = 19, 171
IU = np.triu_indices(N, 1)


def _table(n, amp, cls_by_rule, frac=0.05):
    d = {"amplitude_rms_uv": np.full(n, amp), "frac_edges_above_null": np.full(n, frac),
         "background_class": cls_by_rule["75pct"]}  # fmt: skip
    for rule, cls in cls_by_rule.items():
        d[f"background_class_{rule}"] = cls
    return pd.DataFrame(d)


def test_amplitude_bands():
    assert [amp_band(a) for a in (1.0, 3.0, 7.0, 20.0)] == [
        "0-2.5 uV",
        "2.5-5 uV",
        "5-10 uV",
        ">= 10 uV",
    ]


def test_background_rule_check_finds_the_rule_that_sees_low_amplitude_suppression():
    # low-amplitude patients that only the all-channel rule calls continuous (ECG-like case)
    low = [
        _table(10, 1.5, {"all": "continuous", "75pct": "suppressed", "median": "suppressed"})
        for _ in range(6)
    ]
    high = [
        _table(10, 20.0, {"all": "continuous", "75pct": "continuous", "median": "discontinuous"})
        for _ in range(6)
    ]
    rep = background_rule_check(low + high)
    r = rep["rules"]
    assert r["all"]["low_amplitude_windows_called_suppressed"]["rate"] == 0.0
    assert r["75pct"]["low_amplitude_windows_called_suppressed"]["rate"] == 1.0
    assert r["75pct"]["active_windows_called_continuous"]["rate"] == 1.0
    assert r["median"]["active_windows_called_continuous"]["rate"] == 0.0  # too eager
    assert r["75pct"]["patients_by_amplitude_band"]["0-2.5 uV"]["suppressed"] == 6
    json.dumps(rep)


def test_signal_above_noise_by_amplitude_band_and_class():
    cls = {"all": "continuous", "75pct": "continuous", "median": "continuous"}
    tables = [_table(8, 15.0, cls, frac=0.2) for _ in range(5)] + [
        _table(8, 3.0, cls, frac=0.05) for _ in range(5)
    ]
    rep = signal_above_noise(tables, "75pct")
    assert rep["all_patients"]["share_above_10pct"]["rate"] == 0.5
    assert rep["by_amplitude_band"][">= 10 uV"]["share_above_10pct"]["rate"] == 1.0
    assert rep["by_amplitude_band"]["2.5-5 uV"]["share_above_7.5pct"]["rate"] == 0.0
    assert rep["windows"]["pooled"] == pytest.approx(0.125)


def test_geometry_sees_a_distance_gradient_beyond_electrode_levels():
    rng = np.random.default_rng(0)
    d = np.linalg.norm(SCALP_XY[IU[0]] - SCALP_XY[IU[1]], axis=1)

    def pats(gradient):
        return [PatientInputs(z=-gradient * d / d.std() + rng.normal(0, 1, (4, E)), halves=None,
                              surrogates=None, topology={}) for _ in range(8)]  # fmt: skip

    flat, graded = geometry(pats(0.0)), geometry(pats(2.0))
    assert flat["distance_r2_beyond_electrodes"]["q50"] < 3 * flat["chance"]
    assert graded["distance_r2_beyond_electrodes"]["q50"] > 0.2
    assert graded["spearman_coupling_vs_distance"]["q50"] < -0.4


def _topo(rng, true, noise_sd, w=8):
    """Candidate values: per-window values = patient's true value + noise; static halves alike."""
    t = {}
    for tag in ("raw", "noderes", "noderes_dist", "residperm", "residperm_dist"):
        for null in ("own", "surr"):
            base = f"cand_{tag}_{null}"
            for r in ("auc", "maxpers", "bars"):
                t[f"{base}_win_{r}_windows"] = true + rng.normal(0, noise_sd, w)
                for h in ("h1", "h2"):
                    t[f"{base}_static_{r}_{h}"] = np.array(
                        true + rng.normal(0, noise_sd / np.sqrt(w))
                    )
            t[f"{base}_static_bars"] = np.array(float(rng.random() < 0.3))
    return t


def test_reliability_of_a_real_patient_signal():
    rng = np.random.default_rng(1)
    pats = [PatientInputs(z=rng.normal(0, 1, (8, E)), halves=None, surrogates=None, topology=_topo(rng, v, 1.0),
                          noise={"nu_edge_noise_sd": rng.uniform(0.02, 0.04), "nu_recorded_min": 20.0})
            for v in rng.normal(0, 1, 60)]  # fmt: skip
    rel = candidate_reliability(pats)["candidates"]["cand_noderes_own_win_auc"]
    # half = mean of 4 windows: var 1 + 1/4, so r = 1 / 1.25 = 0.8 and reliability 0.89
    assert 0.75 < rel["reliability"] < 0.97 and rel["n"] == 60
    assert rel["reliability_noise_adjusted"] > 0.7  # unrelated to the noise level: survives
    assert rel["reliability_ci"][0] < rel["reliability"] < rel["reliability_ci"][1]


def test_split_half_reliability_alone_passes_pure_noise_but_the_adjusted_one_does_not():
    rng = np.random.default_rng(2)
    pats = []
    for _ in range(60):
        sd = rng.uniform(0.01, 0.06)  # patients differ only in their estimation noise
        pats.append(PatientInputs(z=rng.normal(0, 1, (8, E)), halves=None, surrogates=None,
                                  topology=_topo(rng, -30 * sd, 0.3),
                                  noise={"nu_edge_noise_sd": sd, "nu_recorded_min": 20.0}))  # fmt: skip
    rel = candidate_reliability(pats)["candidates"]["cand_noderes_own_win_auc"]
    assert rel["reliability"] > 0.7  # the noise level is itself reliable
    assert rel["reliability_noise_adjusted"] < 0.3


def test_loop_presence_shares():
    rng = np.random.default_rng(3)
    pats = [PatientInputs(z=rng.normal(0, 1, (8, E)), halves=None, surrogates=None, topology=_topo(rng, 0.0, 1.0))
            for _ in range(10)]  # fmt: skip
    for p in pats:
        p.topology["cand_residperm_own_win_bars_windows"] = np.array(
            [1, 0, 0, 0, 2, 0, 0, 0], float
        )
    lp = loop_presence(pats)["candidates"]["residperm_own"]
    assert lp["win"]["share_with_bar"]["rate"] == 0.25 and lp["win"]["share_with_bar"]["n"] == 80
    assert lp["static"]["share_with_bar"]["n"] == 10


def test_stage7_end_to_end_on_the_pipeline_dataset(cfg_pilot, tmp_path, fast_topology, monkeypatch):
    c = _cfg(_dataset(tmp_path, cfg_pilot), analysis_minutes=4)
    stage3.run(c, "P1")
    stage4.run(c, "P1")
    stage6.run(c, "P1")
    monkeypatch.setattr(stage7, "load_patient_ids", lambda cfg, subset: ["P1"])
    stage7.run_diagnostics(c)
    out = Paths.from_config(c).pilot_dir
    names = {"electrode_strength", "background_rule", "signal_above_noise", "signal_vs_surrogates", "geometry",
             "reliability", "redundancy", "loop_presence", "null_calibration", "planted_loops",
             "excess_curves", "stage8_inputs", "signal_quality"}  # fmt: skip
    assert {f.stem for f in out.glob("*.json")} == names | {"pilot_report", "decide_trace"}
    assert (out / "proposed_locks.yaml").exists()  # the rules ran; nothing was locked
    rep = json.loads((out / "pilot_report.json").read_text())
    assert rep["n_pilot_patients"] == 1 and rep["n_with_topology"] == 1
    cal = rep["null_calibration"]["own_null_with_surrogates_as_data"]["noderes_win"][
        "false_positive_rate"
    ]
    assert cal["n"] == 5 * 10  # all 5 usable windows (window mean) x every surrogate
    text = (out / "pilot_report.json").read_text()
    assert "P1" not in text and "NaN" not in text  # no identifiers; NaN written as null
    assert rep["background_rule"]["available"] and rep["signal_above_noise"]["available"]
    ec = rep["excess_curves"]
    grid_n = len(ec["grid"])
    assert ec["candidates"]["noderes_own_win"]["n"] == 1
    assert len(ec["candidates"]["noderes_own_win"]["mean"]) == grid_n
    ref = rep["null_calibration"]["own_null_with_surrogates_as_data"]["noderes_win"]["excess_curve"]
    assert ref["n"] == 1 and len(ref["mean"]) == grid_n
    trace = json.loads((out / "decide_trace.json").read_text())
    assert "chosen" in trace


# ---- tests 8/8b, 11 and the chance reference ----------------------------------------------------


def test_clique_features_count_a_known_graph():
    z = np.zeros(E)
    k4 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]  # the 6 strongest edges form a 4-clique
    extra = [(5, 6), (7, 8), (9, 10)]  # then 3 disjoint edges: 9 edges = density 0.05
    for rank, (i, j) in enumerate(k4 + extra):
        z[int(np.flatnonzero((IU[0] == i) & (IU[1] == j))[0])] = 10.0 - rank
    f = red.clique_features(z)
    n = red.DENSITIES.size
    assert f[0] == 4 and f[n] == 1  # 4 triangles, one 4-clique at the first density
    assert np.all(np.diff(f[:n]) >= 0) and np.all(
        np.diff(f[n : 2 * n]) >= 0
    )  # counts grow with density
    assert 0 < f[-1] < 18  # Betti-0 area: 18 spanning-tree edges, each with value <= 1


def test_cv_r2_recovers_a_linear_signal_and_not_noise():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 6))
    y = x[:, 0] + 0.5 * x[:, 1] + rng.normal(0, 0.5, 120)
    assert red.cv_r2(y, x) > 0.7
    assert red.cv_r2(rng.normal(size=120), x) < 0.1
    assert np.isnan(red.cv_r2(y[:10], x[:10]))  # too few patients for 10 folds


def test_redundancy_separates_clique_counts_from_independent_signal():
    rng = np.random.default_rng(1)
    pats, signal = [], rng.normal(size=60)
    for p in range(60):
        z = rng.normal(0, 1, (4, E)) + rng.uniform(0, 1.5) * (lambda a: a[IU[0]] + a[IU[1]])(
            rng.normal(size=N)
        )
        # triangles at density 0.30 (between-patient SD ~1.7): the signal dominates the 0.05 noise
        tri = np.mean([red.clique_features(red.ranking_input(w, "node_residual"))[5] for w in z])
        topo = {"cand_noderes_own_win_auc": np.array(-0.1 * tri + rng.normal(0, 0.05)),
                "cand_noderes_own_win_maxpers": np.array(signal[p] + rng.normal(0, 0.3))}  # fmt: skip
        pats.append(PatientInputs(z=z, halves=None, surrogates=None, topology=topo,
                                  benchmarks={"bm_clustering": rng.normal(), "bm_amplitude": rng.normal()}))  # fmt: skip
    rel = {"candidates": {"cand_noderes_own_win_auc": {"reliability": 0.9},
                          "cand_noderes_own_win_maxpers": {"reliability": 0.9}}}  # fmt: skip
    rep = red.redundancy_report(pats, rel)["candidates"]
    a, m = rep["cand_noderes_own_win_auc"], rep["cand_noderes_own_win_maxpers"]
    assert a["r2_clique"] > 0.6 and a["unique_vs_all"] < 0.3  # a triangle count in disguise
    assert m["r2_all"] < 0.15 and m["unique_vs_all"] > 0.75  # not in any comparator
    assert (
        rep["cand_raw_surr_static_bars"]["n"] == 0
    )  # absent candidates are reported, not invented


def test_planted_ring_is_chordless_and_found_more_often_when_stronger(cfg_pilot, fast_topology):
    rng = np.random.default_rng(2)
    for _ in range(20):
        e = ring_edges(rng)
        nodes = {int(v) for k in e for v in (IU[0][k], IU[1][k])}
        assert len(e) == 4 and len(set(e.tolist())) == 4 and len(nodes) == 4  # a 4-cycle
    c = dataclasses.replace(
        cfg_pilot,
        topology=dataclasses.replace(cfg_pilot.topology, perm_null_orders=30),
        pilot_tests=dataclasses.replace(
            cfg_pilot.pilot_tests, planted_strengths_sd=[1.0, 8.0], planted_windows_per_patient=2
        ),  # fmt: skip
    )
    pats = []
    for _ in range(8):
        z = rng.normal(0, 0.02, (6, E))
        h = np.stack([z + rng.normal(0, 0.02, z.shape), z - rng.normal(0, 0.02, z.shape)], axis=1)
        pats.append(PatientInputs(z=z, halves=h, surrogates=None, topology={}))
    rep = planted_report(c, pats)["candidates"]
    # residual_perm is the ranking that can see a ring (node_residual barely can: toy 10 % vs 49 %)
    for key in ("residperm_own_win", "residperm_own_static"):
        s = rep[key]["strengths_sd"]
        assert s["8"]["detection"]["rate"] > s["1"]["detection"]["rate"], key
        assert s["8"]["detection"]["rate"] > s["8"]["unplanted"]["rate"], key
    assert rep["noderes_own_win"]["strengths_sd"]["8"]["detection"]["n"] == 8 * 2
    assert rep["noderes_own_static"]["strengths_sd"]["8"]["detection"]["n"] == 8
    assert set(rep) == {f"{t}_own_{a}" for t in ("raw", "noderes", "noderes_dist", "residperm", "residperm_dist")
                        for a in ("win", "static")}  # fmt: skip


def test_signal_vs_surrogates_reference():
    rng = np.random.default_rng(3)

    def pat(coupled: float = 0.0, shared: float = 0.0):
        s = rng.normal(0, 1, (6, 10, E))
        # data noise shared by the edges of a window (no coupling): the window's share above the
        # surrogate threshold swings up and down, more than independent surrogate edges can
        z = rng.normal(0, 1, (6, E)) + shared * rng.normal(size=(6, 1))
        z[:, :34] += coupled  # 20 % of edges coupled
        return PatientInputs(z=z, halves=None, surrogates=s, topology={})

    null_like = signal_vs_surrogates([pat() for _ in range(30)])
    shared = signal_vs_surrogates([pat(shared=0.8) for _ in range(30)])
    coupled = signal_vs_surrogates([pat(coupled=3.0) for _ in range(30)])
    assert (
        abs(null_like["pooled_upper"] - 0.05) < 0.02
        and abs(null_like["pooled_lower"] - 0.05) < 0.02
    )
    assert abs(null_like["excess_share"]) < 0.25
    # shared noise inflates both tails alike: the mirror cancels it, the surrogate reference does not
    assert abs(shared["excess_share"]) < 0.25
    assert (
        shared["share_coupled"]["rate"]
        > shared["surrogate_reference"]["share_above_7.5pct"]["rate"] + 0.2
    )
    assert coupled["excess_share"] > 0.8 and coupled["pooled_upper"] > 0.15
    assert not signal_vs_surrogates([PatientInputs(z=np.zeros((2, E)), halves=None, surrogates=None,
                                                   topology={})])["available"]  # fmt: skip
