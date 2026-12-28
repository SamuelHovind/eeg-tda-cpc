"""Which measures go on, what is tested against CPC, and what may be said about it."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from eegtda import cpc_test
from eegtda import milestone1 as m
from eegtda.benchmarks.graph_measures import DENSITIES, clique_features
from eegtda.cohort import metadata, reporting
from eegtda.export import mask
from eegtda.paths import Paths
from eegtda.stats.association import holm, trend
from eegtda.stats.incremental import added_value, noise_corrected
from eegtda.stats.prediction import cv_r2
from eegtda.topology.graph_topology import N_EDGES, residual
from eegtda.utils.outcome_guard import outcome_blind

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
def quick(cfg, tmp_path):
    return dataclasses.replace(cfg, root=tmp_path, stats=dataclasses.replace(cfg.stats, n_bootstrap=60, n_repeats=1))


def test_the_lists_are_the_ones_in_the_documents():
    assert len(m.ORDINARY) == 32 and len(m.ordinary_names(True)) == 52
    five = ("longest", "total", "entropy", "number", "landscape")
    assert m.COMPARED == {p: tuple(f"{p}_{k}" for k in five) for p in ("coupling", "signal")}
    assert m.MAIN == {"coupling": "coupling_longest", "signal": "signal_longest"} and set(m.SIMPLE) < set(m.ORDINARY)
    assert not set(m.BLOCKS) & set(m.ordinary_names(True)) and len(set(m.ordinary_names(True))) == 52
    text = (REPO / "docs" / "6_ordinary_measures_and_sources.md").read_text(encoding="utf-8")
    assert "(32)" in text and "(20)" in text


def test_milestone1_lets_repeatable_measures_go_on_and_never_reads_cpc(cfg):
    ps, cpc = cohort(150, own=0.5)
    use(cfg, ps, cpc)
    with outcome_blind():
        ps = m.load(cfg, [p["id"] for p in ps])
        rep = m.analyse(ps, RULES)
    assert rep["n"] == 138 and set(rep["goes_on"]) == {n for v in m.COMPARED.values() for n in v}
    a = rep["measures"]["signal_longest"]
    assert 0.6 < a["reliability"] < 0.95 and a["unique"] > 0.25 and rep["ordinary_measures"] == {"coupling": 32, "signal": 52}
    assert 0.8 < rep["ordinary_repeatability"]["signal"]["median"] <= 1
    keep = lambda: [dict(p) for p in ps]  # noqa: E731
    few = {k: v for k, v in RULES.items()}
    bad = keep()  # surrogates that lie above the data
    for p in bad:
        p["pn_ta_surrogates"] = p["pn_ta_surrogates"] + 0.05 * (np.arange(N_EDGES) % 5 == 0)
    assert "not calibrated" in m.analyse(bad, few)["measures"]["coupling_total"]["decision"]
    for p in ps:
        for k in ("e1_longest", "m1_ta_longest_avg"):
            p[f"{k}_half"] = np.random.default_rng(int(p["id"][-3:])).normal(size=2)
        p["pn_ta_z"] = p["pn_ta_z"] * 0  # no coupling at all
    rep = m.analyse(ps, RULES)
    assert set(rep["goes_on"]) == set(m.COMPARED["signal"][1:]) and "not measurable" in rep["measures"]["coupling_total"]["decision"]
    assert "not repeatable enough" in rep["measures"]["signal_longest"]["decision"]
    assert any("NO" in line for line in m.table(rep))


def test_unique_is_judged_from_the_other_half():
    rng = np.random.default_rng(0)
    t, noise = rng.normal(size=300), rng.normal(size=(2, 300))
    h, other = (t + noise).T, np.stack([noise.T[:, [k]] + 0.01 * rng.normal(size=(300, 1)) for k in (0, 1)])
    r = m.reliability(h)
    assert m.uniqueness(h.mean(1), h, other.mean(0), other, r) > 0.9  # they share only the noise of each half
    same = np.stack([t[:, None] + 0.1 * rng.normal(size=(300, 1))] * 2)
    assert m.uniqueness(h.mean(1), h, same.mean(0), same, r) < 0.25


def test_load_gives_each_half_its_own_building_blocks(cfg):
    ps, cpc = cohort(3)
    use(cfg, ps, cpc)
    p = m.load(cfg, ["patient-001"])[0]
    g = DENSITIES.size
    for i in (0, 1):
        f = clique_features(residual(ps[1]["pn_ta_halves"][i]))
        assert p["x_triangles_half"][i] == f[:g].mean() and p["x_four_cliques_half"][i] == f[g : 2 * g].mean()
        assert p["x_mean_delta_half"][i] == pytest.approx(ps[1]["pn_delta_halves"][i].mean())


def test_every_patient_keeps_his_own_sex_and_layout(cfg):
    ps, cpc = cohort(60)
    ids = [p["id"] for p in ps]
    use(cfg, ps, cpc, {k: "male" if i < 20 else "female" for i, k in enumerate(ids)})
    t = Paths.from_config(cfg).recordings_table
    r = pd.read_parquet(t)
    n = r["patient_id"].str[-3:].astype(int)
    r["layout_id"] = np.where(n < 25, "A", np.where(n < 57, "B", "rare"))
    r.to_parquet(t)
    z, strata = cpc_test.covariates(cfg, ids)
    assert z[:, 0].tolist() == [1.0] * 20 + [0.0] * 40 and z.shape[1] == 3  # sex, layouts A / B / other
    assert z[:, 1].tolist() == [0.0] * 25 + [1.0] * 32 + [0.0] * 3 and z[57:, 2].tolist() == [1.0] * 3
    assert len(set(strata[:20])) == 1 and strata[0] != strata[30]


@pytest.mark.parametrize(("own", "strength", "expected"), [(0.5, 1.2, True), (0.5, 0.0, False)])
def test_only_information_that_ordinary_measures_lack_is_shown(quick, own, strength, expected):
    ps, cpc = cohort(260, seed=3, own=own, by_severity=strength)
    use(quick, ps, cpc)
    m1 = m.analyse(m.load(quick, metadata.eligible_ids(quick)), RULES)
    rep = cpc_test.run(quick, QUICK, m1["goes_on"])
    for part, names in m.COMPARED.items():
        a = {n: rep["results"][n]["added"] for n in names}
        main = a.pop(m.MAIN[part])
        assert main["shown"] is expected and main["p_final"] == main["p"] and "p_noise_corrected" in main
        assert main["ordinary_measures"] == (32 if part == "coupling" else 52) and main["auroc_ordinary"] > 0.55
        assert "with_suppressed_patients" in main and ("beyond_building_blocks" in main) == (part == "coupling")
        assert {n: v["p_final"] for n, v in a.items()} == holm({n: v["p"] for n, v in a.items()})
        assert rep["results"][m.MAIN[part]]["auroc_alone"] > 0.5
    assert set(rep["results"]) == set(m.MEASURES)  # everything is reported, ten are tested
    assert sum("added" in v for v in rep["results"].values()) == 10
    text = "\n".join(cpc_test.table(mask(json.loads(json.dumps(rep, default=float))), m1))
    assert ("ADDS to" in text) is expected and ("adds (exploratory)" in text or not expected) and "patient-0" not in text


def test_ordinary_information_in_small_differences_is_not_lost(quick):
    """CPC and the loops follow the difference of two ordinary measures that are almost the same."""
    ps, _ = cohort(300, seed=5)
    rng, found = np.random.default_rng(0), []
    who = [p for p in ps if p["pn_suppression"] < 0.5]
    for _ in range(3):
        level, gap = 2 * rng.normal(size=len(who)), rng.normal(size=len(who))
        for p, a, b in zip(who, level, gap):
            p["pn_signal"] = p["pn_signal"].copy()
            p["pn_signal"][:2] = a + 0.35 * b, a - 0.35 * b
            p["pn_signal_halves"] = np.stack([p["pn_signal"]] * 2)
            p["m1_ta_longest_avg"] = b + 0.3 * rng.normal()
            p.update(x_mean_delta=0.0, x_mean_delta_half=np.zeros(2))
        y = np.digitize(1.5 * gap + rng.logistic(size=len(who)), [-0.4, 0.3])
        cpc = pd.Series(np.array([1.0, 3.0, 5.0])[y], index=[p["id"] for p in who])
        use(quick, who, cpc)
        rules = {**QUICK, "cpc_test": {**QUICK["cpc_test"], "n_permutations": 39}}
        found.append(cpc_test.added(quick, rules, who, who, "coupling_longest", cpc, 20, rng)["p"] <= 0.05)
    assert sum(found) <= 1


def test_small_groups(quick):
    ps, cpc = cohort(150, own=0.5)
    few = np.flatnonzero(cpc.to_numpy() == 3)
    cpc.iloc[few[8:]] = 4  # 8 patients with CPC 3: they join CPC 4-5
    use(quick, ps, cpc)
    rep = cpc_test.run(quick, QUICK, ["signal_longest"])
    r = rep["results"]["signal_longest"]
    assert set(r["groups"]) == {"CPC 1-2", "CPC 3-5"} and "added" in r
    assert "added" not in rep["results"]["signal_total"]
    use(quick, ps[:30], cpc[:30])
    rep = cpc_test.run(quick, QUICK, ["signal_longest"])
    assert "fewer than 20" in rep["results"]["signal_longest"]["not_shown"]
    assert "NOT TESTED" in "\n".join(cpc_test.table(rep, {"measures": {}}))


def test_groups_are_formed_for_each_measure(quick):
    ps, cpc = cohort(260, own=0.5)
    calm = [i for i, p in enumerate(ps) if p["pn_suppression"] < 0.5]
    three = [i for i in calm if cpc.iloc[i] == 3]
    cpc.iloc[three[21:]] = 4
    for i in three[:2]:  # two of the 21 have no signal measure
        for k in m.SIGNAL.values():
            ps[i][k], ps[i][f"{k}_half"] = np.nan, np.full(2, np.nan)
    use(quick, ps, cpc)
    rep = cpc_test.run(quick, QUICK, ["signal_longest", "coupling_longest"])["results"]
    assert set(rep["coupling_longest"]["groups"]) == {"CPC 1-2", "CPC 3", "CPC 4-5"}
    g = rep["signal_longest"]["groups"]
    assert set(g) == {"CPC 1-2", "CPC 3-5"} and str(g["CPC 3-5"]["n"]).startswith("up to") and "added" in rep["signal_longest"]


def test_group_sizes_never_give_a_small_count_away():
    n = {"CPC 1-2": 11, "CPC 3": 3, "CPC 4-5": 6}
    assert reporting.hide_groups(n, n, 0) == {"CPC 1-2": 11, "CPC 3": "<5", "CPC 4-5": "*"}
    n = {"CPC 1-2": 97, "CPC 3": 29, "CPC 4-5": 111}
    assert reporting.hide_groups(n, n, 3)["CPC 3"] == "*"  # 240 - 97 - 29 - 111 = 3 without a CPC
    assert reporting.hide_groups({**n, "CPC 3": 27}, n, 0) == {"CPC 1-2": 97, "CPC 3": "up to 29", "CPC 4-5": 111}


def test_what_may_be_said():
    good = {"shown": True, "fit_ok": True, "p_noise_corrected": 0.01, "beyond_building_blocks": {"odds_ratio_ci": [1.1, 2.0]}}
    say = lambda part, a, calm=0.7: cpc_test.verdict({"part": part, "added": {**good, **a}}, {"reliability_little_suppression": calm})  # noqa: E731
    assert say("coupling", {})[0] == "ADDS to ordinary measures" == say("signal", {})[0]
    assert say("signal", {})[1].startswith("Also shown") and "might explain" in say("signal", {"p_noise_corrected": 0.2})[1]
    assert "BURSTS" in say("signal", {}, None)[0]
    assert "not shown for loops" in say("coupling", {"beyond_building_blocks": {"odds_ratio_ci": [0.9, 2.0]}})[0]
    assert say("coupling", {"shown": False})[0].startswith("NOT SHOWN")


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
        z = rng.normal(size=(n, 1))
        plain.append(noise_corrected(y, z, whole, np.stack([whole, whole]), x) < 0.05)
        corrected.append(noise_corrected(y, z, whole, halves, x) < 0.05)
        real.append(noise_corrected(y2, z, whole, halves, x + own) < 0.05)
    assert np.mean(plain) > 0.6 and np.mean(corrected) < 0.25 and np.mean(real) > 0.8


def test_trend_holm_and_prediction():
    rng = np.random.default_rng(0)
    g = np.repeat([0, 1, 2], 60)
    est, ci = trend(0.5 * g + rng.normal(size=180), g, np.zeros((180, 0)), 200, rng)
    assert ci[0] < est < ci[1] and 0.3 < est < 0.6
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    x = rng.normal(size=(100, 90))
    assert cv_r2(x[:, 0] + 0.1 * rng.normal(size=100), x) > 0.3 > 0.1 > cv_r2(rng.normal(size=100), x)
