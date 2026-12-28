"""Which measures go on, what is tested against CPC, and what may be said about it."""

import dataclasses
import json

import numpy as np
import pytest
import yaml

from eegtda import cpc_test
from eegtda import milestone1 as m
from eegtda.classify import compare
from eegtda.export import mask
from eegtda.stats.association import holm, trend
from eegtda.stats.incremental import added_value, noise_corrected
from eegtda.stats.prediction import cv_r2

from .cohort import cohort, use
from .conftest import REPO

RULES = yaml.safe_load((REPO / "configs" / "m1_rules.yaml").read_text())
QUICK = {**RULES, "cpc_test": {**RULES["cpc_test"], "n_permutations": 99}}


@pytest.fixture(autouse=True)
def small_trees(monkeypatch):
    import sklearn.ensemble

    real = sklearn.ensemble.ExtraTreesRegressor
    monkeypatch.setattr(sklearn.ensemble, "ExtraTreesRegressor", lambda n, **k: real(25, **k))


@pytest.fixture
def quick(cfg):
    return dataclasses.replace(cfg, stats=dataclasses.replace(cfg.stats, n_bootstrap=60, n_repeats=1))


def test_the_lists_are_the_ones_in_the_documents():
    assert len(m.ORDINARY) == 32 and len(m.ordinary_names(True)) == 52
    assert m.JUDGED == {"coupling": ("coupling_longest", "coupling_total"), "signal": ("signal_total", "signal_entropy")}
    assert not set(m.BLOCKS) & set(m.ordinary_names(True)) and len(set(m.ordinary_names(True))) == 52
    text = (REPO / "docs" / "6_ordinary_measures_and_sources.md").read_text(encoding="utf-8")
    assert "(32)" in text and "(20)" in text


def test_milestone1_lets_repeatable_measures_go_on_and_never_reads_cpc():
    ps, _ = cohort(150, own=0.5)
    rep = m.analyse(ps, RULES)
    assert rep["n"] == 138 and set(rep["goes_on"]) == {n for v in m.JUDGED.values() for n in v}
    a = rep["measures"]["signal_total"]
    assert 0.6 < a["reliability"] < 0.95 and a["unique"] > 0.25 and rep["ordinary_measures"] == {"coupling": 32, "signal": 52}
    none = m.analyse(cohort(150)[0], RULES)["measures"]["signal_total"]
    assert none["unique"] < a["unique"] - 0.15
    for p in ps:
        for k in ("e1_total", "m1_ta_longest_avg"):
            p[f"{k}_half"] = np.random.default_rng(int(p["id"][-3:])).normal(size=2)
        p["pn_ta_z"] = p["pn_ta_z"] * 0  # no coupling at all
    rep = m.analyse(ps, RULES)
    assert rep["goes_on"] == ["signal_entropy"] and "not measurable" in rep["measures"]["coupling_total"]["decision"]
    assert "not repeatable enough" in rep["measures"]["signal_total"]["decision"]
    assert any("NO" in line for line in m.table(rep))


@pytest.mark.parametrize(("own", "strength", "expected"), [(0.5, 1.2, True), (0.5, 0.0, False)])
def test_only_information_that_ordinary_measures_lack_is_shown(monkeypatch, quick, own, strength, expected):
    ps, cpc = cohort(260, seed=3, own=own, by_severity=strength)
    use(monkeypatch, ps, cpc)
    m1 = m.analyse(ps, RULES)
    rep = cpc_test.run(quick, QUICK, m1["goes_on"])
    for part, names in m.JUDGED.items():
        shown = [rep["results"][n]["added"]["shown"] for n in names]
        assert any(shown) is expected, part
        for n in names:
            a = rep["results"][n]["added"]
            assert a["p"] <= a["p_holm"] <= 2 * a["p"] + 1e-9 and a["ordinary_measures"] == (32 if part == "coupling" else 52)
            assert "with_suppressed_patients" in a and ("beyond_building_blocks" in a) == (part == "coupling")
    assert set(rep["results"]) == set(m.MEASURES)  # everything is reported, only four are tested
    assert sum("added" in v for v in rep["results"].values()) == 4
    text = "\n".join(cpc_test.table(mask(json.loads(json.dumps(rep, default=float))), m1))
    assert ("ADDS to" in text) is expected and "patient-0" not in text


def test_small_groups(monkeypatch, quick):
    ps, cpc = cohort(150, own=0.5)
    few = np.flatnonzero(cpc.to_numpy() == 3)
    cpc.iloc[few[8:]] = 4  # 8 patients with CPC 3: they join CPC 4-5
    use(monkeypatch, ps, cpc)
    rep = cpc_test.run(quick, QUICK, ["signal_total"])
    r = rep["results"]["signal_total"]
    assert set(r["groups"]) == {"CPC 1-2", "CPC 3-5"} and "added" in r
    assert rep["results"]["signal_entropy"]["role"] == "judged, did not pass Milestone 1"
    use(monkeypatch, ps[:30], cpc[:30])
    rep = cpc_test.run(quick, QUICK, ["signal_total"])
    assert "fewer than 20" in rep["results"]["signal_total"]["not_shown"]
    assert "not tested" in "\n".join(cpc_test.table(rep, {"measures": {}}))


def test_what_may_be_said():
    good = {"shown": True, "fit_ok": True, "p_noise_corrected": 0.01, "beyond_building_blocks": {"odds_ratio_ci": [1.1, 2.0]}}
    say = lambda part, a, calm=0.7: cpc_test.verdict("x", {"part": part, "added": {**good, **a}}, {"reliability_little_suppression": calm})  # noqa: E731
    assert say("coupling", {}) == "ADDS to ordinary measures" == say("signal", {})
    assert "more precisely" in say("signal", {"p_noise_corrected": 0.2}) and "bursts" in say("signal", {}, None)
    assert "not loops" in say("coupling", {"beyond_building_blocks": {"odds_ratio_ci": [0.9, 2.0]}})
    assert say("coupling", {"shown": False}).startswith("NOT SHOWN")


def test_a_model_that_cannot_be_fitted_shows_nothing():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 30)
    r = added_value(y, rng.normal(size=(60, 2)), y + 1e-3 * rng.normal(size=60), np.zeros(60), rng, 19, 20, 5, 1)
    assert r["fit_ok"] or r["p"] == 1.0


def test_noise_correction_removes_what_noisy_ordinary_measures_leave_behind():
    plain, corrected, real = [], [], []
    for s in range(30):
        rng = np.random.default_rng(s)
        n, t, own = 400, rng.normal(size=(400, 2)), rng.normal(size=400)
        halves = np.stack([np.repeat(t, 3, axis=1) + 1.6 * rng.normal(size=(n, 6)) for _ in range(2)])
        whole = halves.mean(axis=0)
        x = t[:, 0] + 0.3 * rng.normal(size=n)  # the same thing, measured better
        y = np.digitize(t[:, 0] + rng.logistic(size=n), [0, 1]).astype(float)
        y2 = np.digitize(t[:, 0] + own + rng.logistic(size=n), [0, 1]).astype(float)
        z = np.zeros((n, 0))
        nothing = np.stack([whole, whole])
        plain.append(noise_corrected(y, z, whole, nothing, x, 0.99) < 0.05)
        corrected.append(noise_corrected(y, z, whole, halves, x, 0.99) < 0.05)
        real.append(noise_corrected(y2, z, whole, halves, x + own, 0.99) < 0.05)
    assert np.mean(plain) > 0.6 and np.mean(corrected) < 0.25 and np.mean(real) > 0.8


def test_the_classifier_gains_only_from_information():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 90)
    a, b = rng.normal(size=(180, 6)) + 0.35 * y[:, None], rng.normal(size=(180, 30))
    none = compare(a, b, y, 1, 4, 1, 100)["gain"]
    b[:, :5] += 0.9 * y[:, None]
    assert abs(none["estimate"]) < 0.08 < compare(a, b, y, 1, 4, 1, 100)["gain"]["estimate"]


def test_trend_holm_and_prediction():
    rng = np.random.default_rng(0)
    g = np.repeat([0, 1, 2], 60)
    est, ci = trend(0.5 * g + rng.normal(size=180), g, np.zeros((180, 0)), 200, rng)
    assert ci[0] < est < ci[1] and 0.3 < est < 0.6
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    x = rng.normal(size=(100, 90))
    assert cv_r2(x[:, 0] + 0.1 * rng.normal(size=100), x) > 0.3 > 0.1 > cv_r2(rng.normal(size=100), x)
