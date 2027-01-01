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
from eegtda.stats.association import max_lr, permute_within, trend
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
    assert len(m.ORDINARY) == 31 and len(m.ordinary_names(True)) == 51
    five = ("number", "longest", "total", "spread", "place")
    assert m.COMPARED == {p: tuple(f"{p}_{k}" for k in (*five, "entropy", "landscape")) for p in ("coupling", "signal")}
    assert m.MAIN == {p: tuple(f"{p}_{k}" for k in five) for p in ("coupling", "signal")} and set(m.SIMPLE) | set(m.SPECTRUM) < set(m.ORDINARY)
    assert len(m.SIMPLE) == 23 and len(m.SPECTRUM) == 10
    assert not set(m.BLOCKS) & set(m.ordinary_names(True)) and len(set(m.ordinary_names(True))) == 51
    text = (REPO / "docs" / "6_ordinary_measures_and_sources.md").read_text(encoding="utf-8")
    assert "(31)" in text and "(20)" in text


def test_milestone1_lets_repeatable_measures_go_on_and_never_reads_cpc(cfg):
    ps, cpc = cohort(150, own=0.5)
    use(cfg, ps, cpc)
    with outcome_blind():
        ps = m.load(cfg, [p["id"] for p in ps])
        rep = m.analyse(ps, RULES)
    assert rep["n"] == 138 and set(rep["goes_on"]) == {n for v in m.COMPARED.values() for n in v}
    a = rep["measures"]["signal_longest"]
    assert 0.6 < a["reliability"] < 0.95 and a["unique"] > 0.25 and rep["ordinary_measures"] == {"coupling": 31, "signal": 51}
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
    assert set(rep["goes_on"]) == set(m.COMPARED["signal"]) - {"signal_longest"} and "not measurable" in rep["measures"]["coupling_total"]["decision"]
    assert "not repeatable enough" in rep["measures"]["signal_longest"]["decision"]
    assert any("NO" in line for line in m.table(rep))


def test_a_measure_is_stopped_only_when_it_is_clearly_not_repeatable(cfg):
    ps, cpc = cohort(150, own=0.5)
    use(cfg, ps, cpc)
    ps = m.load(cfg, [p["id"] for p in ps])
    rng = np.random.default_rng(0)
    for spread, stops in ((1.5, False), (4.0, True)):  # near the limit, and far below it
        for p in ps:
            t = p["e1_total"] if "t" not in p else p["t"]
            p["t"], p["e1_entropy_half"] = t, t + spread * 1.4 * rng.normal(size=2)
        v = m.analyse(ps, RULES)["measures"]["signal_entropy"]
        assert v["reliability"] < 0.5 and v["low_repeatability"] and v["decision"].startswith("stops") is stops


def test_what_is_left_after_the_ordinary_measures():
    rng = np.random.default_rng(0)
    o, own, noise = rng.normal(size=(2000, 6)), rng.normal(size=2000), rng.normal(size=(2000, 2))
    h = (2 * o[:, 0] + own)[:, None] + noise  # half of the rest in one half is noise
    v = m.left_over(h.mean(1), h, o)
    assert v["share"] == pytest.approx(1.5 / 5.5, abs=0.03) and v["repeatability"] == pytest.approx(2 / 3, abs=0.05)
    assert v["repeatability_before"] == pytest.approx(10 / 11, abs=0.02)
    few, many = (m.left_over(h[:n].mean(1), h[:n], o[:n])["odds_ratio"] for n in (100, 400))
    assert few > many > v["odds_ratio"] > 1
    assert np.isnan(m.left_over(h[:20].mean(1), h[:20], o[:20])["share"])


def test_too_few_patients_to_say_what_is_left(cfg):
    ps, cpc = cohort(40, own=0.5)
    use(cfg, ps, cpc)
    rep = m.analyse(m.load(cfg, [p["id"] for p in ps]), RULES)
    assert np.isnan(rep["measures"]["signal_longest"]["left"]["share"]) and "are left; repeat" not in "\n".join(m.table(rep))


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
        assert any(a[n]["shown"] for n in m.MAIN[part]) is expected
        for n in m.MAIN[part]:
            main = a[n]
            assert "p_noise_corrected" in main and rep["results"][n]["role"] == "main"
            assert main["ordinary_measures"] == (31 if part == "coupling" else 51) and main["auroc_ordinary"] > 0.55
            assert "with_suppressed_patients" in main and ("beyond_building_blocks" in main) == (part == "coupling")
            assert main["with_fewer_measures"]["ordinary_measures"] == (23 if part == "coupling" else 10)
            assert ("with_little_suppression" in main) == (part == "signal") and 0 < m1["measures"][n]["left"]["share"] < 1
            assert rep["results"][n]["auroc_alone"] > 0.5
        assert all("p_noise_corrected" not in a[n] for n in names if n not in m.MAIN[part])
        assert all(1 >= v["p_final"] >= v["p"] > 0 and "lr_permuted" not in v and "lr" not in v for v in a.values())
    assert set(rep["results"]) == set(m.MEASURES)  # everything is reported, fourteen are tested
    assert sum("added" in v for v in rep["results"].values()) == 14
    assert np.shape(rep["persistence_images"]["signal"]["CPC 1-2"]["mean"]) == (30, 30)
    assert np.shape(rep["landscapes"]["coupling"]["CPC 3"]["mean"]) == (5, 57)
    text = "\n".join(cpc_test.table(mask(json.loads(json.dumps(rep, default=float))), m1))
    assert ("LOOPS ADD to" in text or "NETWORK STRUCTURE ADDS" in text) is expected and ("adds (exploratory)" in text or not expected) and "patient-0" not in text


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


def test_shares_of_patients_give_no_small_count_away():
    assert reporting.shares({"4": 200, "5": 100, "6 or more": 50}, 1) == {"4": "57 %", "5": "29 %", "6 or more": "14 %"}
    assert reporting.shares({"4": 60, "5": 30, "6 or more": 3}, 5) == {"4": "65 %", "5": "*", "6 or more": "<5"}
    assert reporting.shares({"above": 300, "below": 5, "neither": 0}, 5) == {"above": "100 %", "below": "under 5 %", "neither": "0 %"}


def test_the_longest_loop_is_described_without_a_test(quick):
    ps, cpc = cohort(260, own=0.5)
    use(quick, ps, cpc)
    ps = m.load(quick, metadata.eligible_ids(quick))
    m1 = m.analyse(ps, RULES)
    g = m1["loops_of_the_network"]
    n = m.loop_groups(m.population(ps, RULES))
    assert sum(n["electrodes"].values()) == sum(n["coupling_longest"].values()) == m1["n"]
    assert g["electrodes"]["4"] == "33 %" and g["coupling_longest_5plus"]["above"] == "50 %"
    assert "THE LONGEST COUPLING LOOP" in "\n".join(m.table(m1))
    rep = cpc_test.run(quick, QUICK, [])
    for k in ("coupling_longest_5plus", "signal_longest_centred", "signal_total_centred"):
        assert rep["results"][k]["role"] == "reported" and "added" not in rep["results"][k] and k in m1["measures"]
    assert set(rep["loops_of_the_network"]) == {"CPC 1-2", "CPC 3", "CPC 4-5"}
    assert "LOOP PER CPC GROUP" in "\n".join(cpc_test.table(rep, m1))


def test_what_may_be_said():
    good = {"shown": True, "fit_ok": True, "p_noise_corrected": 0.01, "beyond_building_blocks": {"odds_ratio_ci": [1.1, 2.0]}}

    def say(part, change, **ms):
        """change: what differs for each main measure from one that is not shown; None: it did not go on."""
        res = {n: {"added": {**good, "shown": False}} for n in m.MAIN[part]}
        for k, v in change.items():
            res[f"{part}_{k}"] = {} if v is None else {"added": {**good, **v}}
        return cpc_test.verdict(part, res, {f"{part}_{k}": v for k, v in ms.items()})

    assert say("coupling", {"longest": {}, "place": {}})[0] == "LOOPS ADD to ordinary measures, through: longest, place"
    assert say("signal", {"spread": {}})[0] == "LOOPS ADD to ordinary measures, through: spread"
    both = say("signal", {"spread": {}, "total": {"p_noise_corrected": 0.2}})[1]
    assert "taken out: spread." in both and "misses many" in both and "misses many" not in say("signal", {"spread": {}})[1]
    low = say("signal", {"total": {}}, total={"low_repeatability": True})
    assert low[0].startswith("LOOPS ADD") and "Low repeatability: total." in low
    near = {"beyond_building_blocks": {"odds_ratio_ci": [0.9, 2.0]}}
    assert "not shown for loops" in say("coupling", {"number": near})[0]
    assert "Beyond triangles, 4-cliques and Betti-0 too: longest." in say("coupling", {"number": near, "longest": {}})
    assert say("coupling", {})[0].startswith("NOT SHOWN")
    one = say("coupling", {"place": None}, place={"decision": "stops: not repeatable enough"})
    assert one[0].startswith("NOT SHOWN") and one[-1] == "Not tested: place (not repeatable enough)"
    assert say("signal", dict.fromkeys(("number", "longest", "total", "spread", "place")))[0].startswith("NOT TESTED")


def test_the_five_main_measures_share_one_correction(quick):
    """One measure with own information is found, the verdict needs the corrected p, and the two compared measures do not enter."""
    ps, cpc = cohort(260, seed=3)
    rng, z = np.random.default_rng(2), (cpc.to_numpy() - 3) / 1.5
    for i, p in enumerate(ps):
        p["e1_place"] = 0.9 * z[i] + rng.normal()
        p["e1_place_half"] = p["e1_place"] + 0.4 * rng.normal(size=2)
    use(quick, ps, cpc)
    full, fewer = (cpc_test.run(quick, QUICK, go)["results"] for go in (list(m.COMPARED["signal"]), list(m.MAIN["signal"])))
    assert full["signal_place"]["added"]["shown"] and full["signal_place"]["role"] == "main"
    assert all(full[n]["added"]["p_final"] == fewer[n]["added"]["p_final"] for n in m.MAIN["signal"])
    assert full["signal_entropy"]["added"]["p_final"] >= full["signal_entropy"]["added"]["p"]


def test_the_figures_are_drawn_from_the_export(quick, tmp_path):
    pytest.importorskip("matplotlib")
    import importlib.util

    ps, cpc = cohort(260)
    use(quick, ps, cpc)
    f = tmp_path / "cpc_test.json"
    f.write_text(json.dumps(mask(json.loads(json.dumps(cpc_test.run(quick, QUICK, []), default=float)))))
    spec = importlib.util.spec_from_file_location("loop_figures", REPO / "scripts" / "loop_figures.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.main([str(f)]) == 0 and {p.name for p in tmp_path.glob("*.png")} == {"loops_coupling.png", "loops_signal.png"}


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
        plain.append(noise_corrected(y, z, whole, np.stack([whole, whole]), x, np.stack([x, x])) < 0.05)
        corrected.append(noise_corrected(y, z, whole, halves, x, np.stack([x, x])) < 0.05)
        real.append(noise_corrected(y2, z, whole, halves, x + own, np.stack([x + own] * 2)) < 0.05)
    assert np.mean(plain) > 0.6 and np.mean(corrected) < 0.25 and np.mean(real) > 0.8


def test_noise_that_the_loops_share_with_the_ordinary_measures_gives_no_credit():
    """As in the CPC test: rank-normal wholes and halves, each with a spread of 1."""
    false, real = [], []
    for s in range(40):
        rng = np.random.default_rng(s)
        n, t, own, bump = 400, rng.normal(size=(400, 2)), rng.normal(size=400), rng.normal(size=(2, 400))
        halves = np.stack([np.repeat(t, 3, axis=1) + 0.4 * rng.normal(size=(n, 6)) + 0.4 * b[:, None] for b in bump])
        y = np.digitize(1.2 * t[:, 0] + rng.logistic(size=n), [0, 1]).astype(float)
        y2 = np.digitize(1.2 * t[:, 0] + own + rng.logistic(size=n), [0, 1]).astype(float)
        r = m.rank_normal
        for out, yy, extra in ((false, y, 0), (real, y2, own)):
            x = np.stack([t[:, 0] + extra + 0.8 * b + 0.3 * rng.normal(size=n) for b in bump])
            out.append(noise_corrected(yy, rng.normal(size=(n, 1)), r(halves.mean(0)), np.stack([r(h) for h in halves]),
                                       r(x.mean(0)[:, None])[:, 0], r(x.T).T) < 0.05)  # fmt: skip
    assert np.mean(false) < 0.2 and np.mean(real) > 0.8


def test_an_electrode_without_links_is_not_connected():
    from eegtda.benchmarks.graph_measures import fiedler_value

    w = np.ones((19, 19)) - np.eye(19)
    assert fiedler_value(w) > 1
    w[0] = w[:, 0] = 0
    assert abs(fiedler_value(w)) < 1e-12 and abs(fiedler_value(0 * w)) < 1e-12


def test_correction_for_several_measures():
    rng = np.random.default_rng(0)
    null = rng.chisquare(1, 1999)
    p = lambda x, c: (1 + np.sum(c >= x)) / 2000  # noqa: E731
    same = max_lr({"a": (5.0, null), "b": (4.0, null), "c": (1.0, null)})  # three names for one measure: no price
    assert same == pytest.approx({"a": p(5, null), "b": p(4, null), "c": p(1, null)})
    other = rng.chisquare(1, 1999)
    two = max_lr({"b": (1.0, other), "a": (5.0, null), "x": (0.0, None)})
    assert two["a"] == pytest.approx(p(5, np.maximum(null, other))) and two["a"] == pytest.approx(2 * p(5, null), rel=0.3)
    assert two["b"] == pytest.approx(p(1, other)) and two["x"] == 1.0  # step-down; a failed fit shows nothing
    strata, keys = np.repeat(["m", "f"], 20), rng.random(40)
    i = permute_within(strata, rng, keys)
    assert sorted(i) == list(range(40)) and (strata[i] == strata).all() and (i == permute_within(strata, rng, keys)).all()


def test_trend_and_prediction():
    rng = np.random.default_rng(0)
    g = np.repeat([0, 1, 2], 60)
    est, ci = trend(0.5 * g + rng.normal(size=180), g, np.zeros((180, 0)), 200, rng)
    assert ci[0] < est < ci[1] and 0.3 < est < 0.6
    x = rng.normal(size=(100, 90))
    assert cv_r2(x[:, 0] + 0.1 * rng.normal(size=100), x) > 0.3 > 0.1 > cv_r2(rng.normal(size=100), x)
