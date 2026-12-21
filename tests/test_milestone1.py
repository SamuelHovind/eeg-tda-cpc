import numpy as np
import pytest

from eegtda.connectivity.pooled import balanced_signs, block_stats, estimate, patient_network
from eegtda.milestone1 import CANDIDATES, analyse
from eegtda.topology.m1 import patient_readouts

RULES = {"population_suppression_max": 0.5, "primary_candidate": "residperm_dist_maxlog", "seed": 1,
         "gates": {"min_excess": 0.10, "max_lower_tail": 0.075, "min_reliability": 0.5,
                   "min_unique": 0.25, "strength_sd": 4, "min_detection": 0.8}}  # fmt: skip


def _spec(rng, k=48, c=19, f=8, lagged=0.0):
    x = rng.normal(size=(k, c, f)) + 1j * rng.normal(size=(k, c, f))
    if lagged:  # channel 1 copies channel 0 with a quarter-cycle lag in every sub-epoch
        x[:, 1] += lagged * 1j * x[:, 0]
    return x


def _patient(rng, i, lagged=0.0, n_surr=40):
    stats = [block_stats(_spec(rng, lagged=lagged), 8) for _ in range(8)]
    pn = patient_network(stats, n_surr, rng, {"ta": None, "theta": np.arange(8) < 4, "alpha": np.arange(8) >= 4})
    conn = {f"pn_{k}": v for k, v in pn.items()}
    conn.update({"pn_amplitude": np.array(20.0 + i), "pn_suppression": np.array(0.1),
                 "pn_mixed_days": np.array(False)})  # fmt: skip
    return {**conn, **patient_readouts(conn), "id": f"P{i}"}


def test_balanced_signs_cancel_a_stationary_coupling():
    rng = np.random.default_rng(0)
    st = block_stats(_spec(rng, lagged=1.0), 8)
    s = balanced_signs(6, 10, rng)
    assert np.allclose(s.sum(axis=1), 0) and (s[:, 0] == 1).all()
    assert len({tuple(r) for r in s}) == 10  # C(5, 3) = 10 distinct patterns
    data, surr = estimate(**st), estimate(**st, signs=s)
    assert data[0] > 0.5 and abs(surr[:, 0].mean()) < 0.05  # edge (0, 1)
    with pytest.raises(ValueError):
        balanced_signs(5, 3, rng)


def test_milestone1_report_on_null_patients():
    rng = np.random.default_rng(3)
    ps = [_patient(rng, i) for i in range(30)]
    rep = analyse(ps, RULES)
    assert rep["n_population"] == 30 and set(rep["candidates"]) == set(CANDIDATES)
    assert abs(rep["measurable"]["excess"]) < 0.2 and not rep["measurable"]["pass"]
    assert rep["calibrated"]["edge_lower_tail"] < 0.075 and rep["calibrated"]["pass"]
    v = rep["candidates"]["residperm_dist_maxlog"]
    assert v["loop_presence"] < 0.2
    det = v["planted"]
    assert det["ring4_6sd"]["detection"] >= det["ring4_2sd"]["detection"]
    assert rep["aim1_pass"] is False  # nothing measurable in pure noise


def test_failures_are_isolated_and_counted(cfg_pilot):
    import json

    from eegtda.paths import Paths
    from eegtda.pipeline import _safe_one, get_stage, report_failures

    st = get_stage(3)
    r = _safe_one(st, cfg_pilot, "NO_SUCH_PATIENT")  # Stage 2 output missing -> caught
    assert r is not None and r[1] == "FileNotFoundError"
    report_failures(cfg_pilot, st, [r], 2)
    f = Paths.from_config(cfg_pilot).results / "failures" / "stage3.json"
    assert json.loads(f.read_text())[0]["error"] == "FileNotFoundError"
    with pytest.raises(RuntimeError):
        report_failures(cfg_pilot, st, [r], 1)
