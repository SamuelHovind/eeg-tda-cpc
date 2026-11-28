"""Stage 7 test 10 (pilot/null_calibration.py): own nulls with surrogates as data, and the
surrogates' lower-tail check."""

import dataclasses
import json

import numpy as np
import pytest

from eegtda.pilot.common import PatientInputs, rate, wilson
from eegtda.pilot.null_calibration import calibration_report, patient_calibration

E, N = 171, 19
IU = np.triu_indices(N, 1)


@pytest.fixture
def cfg(cfg_pilot, fast_topology):
    topo = dataclasses.replace(cfg_pilot.topology, perm_null_orders=40)
    pt = dataclasses.replace(cfg_pilot.pilot_tests, calibration_draws_per_window=6,
                             calibration_perm_draws_per_window=2, calibration_static_draws=6,
                             calibration_static_perm_draws=3)  # fmt: skip
    return dataclasses.replace(cfg_pilot, topology=topo, pilot_tests=pt)


def _patient(rng, w=6, s=8, levels=0.0, data_sd=1.0, surr_sd=1.0):
    """Skewed, zero-centred dwPLI^2-like noise (gamma - 1: the debiased estimator has mean 0 without
    coupling) plus electrode levels shared by data and surrogates."""
    lv = levels * (lambda a: a[IU[0]] + a[IU[1]])(rng.normal(size=N))
    z = lv + data_sd * (rng.gamma(1.0, 1.0, (w, E)) - 1.0)
    surr = lv + surr_sd * (rng.gamma(1.0, 1.0, (w, s, E)) - 1.0)
    return PatientInputs(z=z, halves=None, surrogates=surr, topology={})


def test_wilson_and_rate():
    lo, hi = wilson(5, 100)
    assert lo < 0.05 < hi and hi - lo < 0.12
    r = rate(np.array([True] * 5 + [False] * 95))
    assert r["rate"] == 0.05 and r["n"] == 100


def test_own_null_calibration_separates_calibrated_and_biased_rankings(cfg):
    rng = np.random.default_rng(0)
    rep = calibration_report(cfg, [_patient(rng, levels=0.6) for _ in range(8)])
    own = rep["own_null_with_surrogates_as_data"]
    assert set(own) == {f"{t}_{a}" for t in ("raw", "noderes", "noderes_dist", "residperm", "residperm_dist")
                        for a in ("win", "static")}  # fmt: skip
    # electrode levels make the raw ranking look structured: excess well below 0
    assert own["raw_win"]["auc_excess"]["mean"] < -0.5
    # the residual rankings remove them: excess near 0, false-positive rate near nominal
    for key in ("noderes_win", "residperm_win"):
        assert abs(own[key]["auc_excess"]["mean"]) < 0.3, key
        assert own[key]["false_positive_rate"]["rate"] < 0.15, key
    assert own["noderes_win"]["false_positive_rate"]["n"] == 8 * 6 * 6
    assert own["residperm_static"]["false_positive_rate"]["n"] == 8 * 3
    json.dumps(rep)  # aggregates only, serialisable


def test_lower_tail_flags_surrogates_narrower_than_the_noise(cfg):
    rng = np.random.default_rng(1)
    matched = patient_calibration(cfg, _patient(rng), rng)["lower_tail"]
    wide = patient_calibration(cfg, _patient(rng, surr_sd=1.5), rng)["lower_tail"]
    narrow = patient_calibration(cfg, _patient(rng, data_sd=1.5), rng)["lower_tail"]
    assert 0.02 < matched.mean() < 0.09
    assert wide.mean() < matched.mean() < narrow.mean()
    assert narrow.mean() > 0.1  # anti-conservative surrogates show up in the lower tail


def test_patients_without_surrogates_are_counted(cfg):
    rng = np.random.default_rng(2)
    p = _patient(rng)
    rep = calibration_report(
        cfg, [p, PatientInputs(z=p.z, halves=None, surrogates=None, topology={})]
    )
    assert rep["n_patients"] == 2 and rep["n_without_surrogates"] == 1
