"""Stage 7 pilot tests (pilot/measurability.py, pilot/reliability.py, pilot/stage.py): known answers
on synthetic inputs, and one end-to-end run on the synthetic pipeline dataset."""

import json

import numpy as np
import pandas as pd
import pytest

from eegtda.benchmarks import stage as stage6
from eegtda.connectivity import stage as stage3
from eegtda.paths import Paths
from eegtda.pilot import stage as stage7
from eegtda.pilot.common import PatientInputs
from eegtda.pilot.measurability import amp_band, background_rule_check, geometry, signal_above_noise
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
    pats = [PatientInputs(z=np.zeros((8, E)), halves=None, surrogates=None, topology=_topo(rng, v, 1.0),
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
        pats.append(PatientInputs(z=np.zeros((8, E)), halves=None, surrogates=None,
                                  topology=_topo(rng, -30 * sd, 0.3),
                                  noise={"nu_edge_noise_sd": sd, "nu_recorded_min": 20.0}))  # fmt: skip
    rel = candidate_reliability(pats)["candidates"]["cand_noderes_own_win_auc"]
    assert rel["reliability"] > 0.7  # the noise level is itself reliable
    assert rel["reliability_noise_adjusted"] < 0.3


def test_loop_presence_shares():
    rng = np.random.default_rng(3)
    pats = [PatientInputs(z=np.zeros((8, E)), halves=None, surrogates=None, topology=_topo(rng, 0.0, 1.0))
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
    names = {"electrode_strength", "background_rule", "signal_above_noise", "geometry", "reliability",
             "loop_presence", "null_calibration"}  # fmt: skip
    assert {f.stem for f in out.glob("*.json")} == names | {"pilot_report"}
    rep = json.loads((out / "pilot_report.json").read_text())
    assert rep["n_pilot_patients"] == 1 and rep["n_with_topology"] == 1
    cal = rep["null_calibration"]["own_null_with_surrogates_as_data"]["noderes_win"][
        "false_positive_rate"
    ]
    assert cal["n"] == 4 * 10  # 4 selected windows x every surrogate
    text = (out / "pilot_report.json").read_text()
    assert "P1" not in text and "NaN" not in text  # no identifiers; NaN written as null
    assert rep["background_rule"]["available"] and rep["signal_above_noise"]["available"]
