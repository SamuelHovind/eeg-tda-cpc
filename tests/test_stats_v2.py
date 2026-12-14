"""Stage 9 v2: the ordinal model, the primary trend test, incremental value, and the whole stage on
synthetic cohorts with planted effects (tests/stats_cohort.py). Known answers: no effect is found
when there is none, a planted unique effect is found and credited as incremental, and an effect that
runs through a classical measure is found by the primary test but not credited as incremental."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from eegtda.decisions import DecisionNotLocked
from eegtda.paths import Paths
from eegtda.plots.stats import draw_all
from eegtda.stats.association import permute_within, trend_test
from eegtda.stats.confirmation import ConfirmationAlreadyRun
from eegtda.stats.export import export
from eegtda.stats.incremental import auroc, fit_reduction, incremental_value
from eegtda.stats.ordinal import fit_po, predict_proba, risk_at_least
from eegtda.stats.plot_data import problems
from eegtda.stats.report import holm, outcome
from eegtda.stats.stage import run_confirmation, run_subset

from .stats_cohort import DECISIONS, write_cohort


# ---- ordinal model --------------------------------------------------------------------------
def _ordinal_data(rng, n=400):
    x = rng.normal(size=(n, 3))
    lat = x @ np.array([0.8, -0.5, 0.0]) + rng.logistic(size=n)
    return x, np.digitize(lat, [-0.5, 1.0]), lat


def test_proportional_odds_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    rng = np.random.default_rng(1)
    x, y, lat = _ordinal_data(rng)
    f = fit_po(y, x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = OrderedModel(pd.Categorical(y, ordered=True), pd.DataFrame(x), distr="logit").fit(
            method="bfgs", disp=False, maxiter=2000)  # fmt: skip
    assert np.allclose(f.coef, np.asarray(r.params)[:3], atol=1e-3)
    assert np.allclose(f.se, np.asarray(r.bse)[:3], atol=1e-3)
    assert f.ll == pytest.approx(r.llf, abs=1e-4)
    yb = (lat > 0).astype(int)  # two categories = logistic regression
    lb = sm.Logit(yb, sm.add_constant(x)).fit(disp=0)
    assert np.allclose(fit_po(yb, x).coef, lb.params[1:], atol=1e-3)


def test_probabilities_and_threshold_only_model():
    rng = np.random.default_rng(2)
    x, y, _ = _ordinal_data(rng, 300)
    f = fit_po(y, x)
    p = predict_proba(f, x)
    assert np.allclose(p.sum(axis=1), 1) and np.allclose(risk_at_least(f, x, 1), 1 - p[:, 0])
    counts = np.bincount(y)
    assert fit_po(y).ll == pytest.approx(float(np.sum(counts * np.log(counts / y.size))), abs=1e-6)
    with pytest.raises(ValueError):
        fit_po(np.array([0, 0, 2, 2]))  # a missing middle category


# ---- primary test ---------------------------------------------------------------------------
def test_permutations_stay_within_strata():
    rng = np.random.default_rng(0)
    strata = np.array(list("aaabbbbcc"))
    for _ in range(20):
        idx = permute_within(strata, rng)
        assert (strata[idx] == strata).all()


def test_trend_test_is_calibrated_and_finds_a_trend():
    rng = np.random.default_rng(5)
    n = 200
    g = rng.choice(3, n, p=[0.4, 0.12, 0.48])
    z = rng.normal(size=(n, 3))
    strata = rng.choice(3, n)
    ps = [
        trend_test(rng.normal(size=n) + z[:, 0], g, z, strata, 99, 0, rng)["p"] for _ in range(200)
    ]
    assert 0.02 <= np.mean(np.array(ps) < 0.05) <= 0.09
    res = trend_test(0.5 * g + rng.normal(size=n), g, z, strata, 199, 200, rng)
    assert (
        res["p"] < 0.01
        and 0.2 < res["estimate"] < 0.8
        and res["ci"][0] < res["estimate"] < res["ci"][1]
    )


# ---- incremental value ----------------------------------------------------------------------
def _inc(rng, kind, n=255):
    z, c, u = rng.normal(size=(n, 4)), rng.normal(size=(n, 10)), rng.normal(size=n)
    r = 0.8 * c[:, 0] + 0.6 * u
    lat = {"null": 0.0, "classical": 1.0 * c[:, 0], "unique": 0.7 * u}[kind] + rng.logistic(size=n)
    return np.digitize(lat, np.quantile(lat, [0.4, 0.52])), z, c, r


@pytest.mark.parametrize("kind,low,high", [("null", 0.0, 0.15), ("classical", 0.0, 0.15),
                                           ("unique", 0.9, 1.0)])  # fmt: skip
def test_incremental_value_credits_only_what_the_comparators_lack(kind, low, high):
    rng = np.random.default_rng(11)
    ps = [incremental_value(*_inc(rng, kind), np.zeros(255), rng, n_boot=1, n_repeats=1)["p"]
          for _ in range(40)]  # fmt: skip
    assert low <= np.mean(np.array(ps) < 0.05) <= high


def test_incremental_outputs_and_permutation_lr():
    rng = np.random.default_rng(3)
    y, z, c, r = _inc(rng, "unique")
    res = incremental_value(y, z, c, r, np.zeros(y.size), rng, n_boot=50, n_repeats=2,
                            lr_method="permutation", n_perm_lr=49)  # fmt: skip
    assert res["p_method"] == "permutation" and res["p"] <= 0.05
    disc = res["discrimination"]
    assert disc["models"]["M1"]["auc"] > disc["models"]["M0"]["auc"]
    assert len(disc["models"]["M1"]["tpr"]) == len(disc["fpr"]) == 101
    assert all(b["n"] >= 5 for b in disc["calibration"]["M1"]["bins"])
    red = fit_reduction(c, [f"c{i}" for i in range(c.shape[1])])
    assert 1 <= red.components.shape[0] <= c.shape[1]
    assert incremental_value(y, z, c, r, np.zeros(y.size), rng, n_boot=1, n_repeats=1,
                             reduction=red)["comparator_columns"] == red.components.shape[0]  # fmt: skip


def test_auroc_and_holm():
    assert auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])) == 0.75
    assert holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}
    assert holm({"a": 0.03, "b": 0.02}) == {"b": 0.04, "a": 0.04}


# ---- the stage ------------------------------------------------------------------------------
def test_outcome_schemes():
    class D:
        group = np.array([0, 1, 2, 0, 2])

    used, y, names = outcome(D, "1-2_vs_4-5")  # type: ignore[arg-type]
    assert used.tolist() == [True, False, True, True, True] and y.tolist() == [0, 1, 0, 1]
    used, y, _ = outcome(D, "1-2_vs_3")  # type: ignore[arg-type]
    assert y.tolist() == [0, 1, 0]


def test_stage9_finds_a_planted_unique_effect(cfg_pilot):
    c = write_cohort(cfg_pilot, effect="unique", size=0.6, seed=1)
    r = run_subset(c, "discovery", fit_frozen=True)
    assert r["primary_key"] == "cand_residperm_own_static_bars"
    assert r["primary"]["p"] < 0.05 and r["primary"]["estimate"] > 0
    assert r["incremental"]["p"] < 0.05
    assert r["mode"] == "descriptive" and r["family"]["method"] is None  # proposed aim2_mode
    assert r["counts"]["n_outside_population"] > 0  # suppressed patients left out, counted
    names = [row["analysis"] for row in r["sensitivities"]]
    assert names[0].startswith("Primary") and "Whole cohort (incl. suppressed)" in names
    survivors = next(row for row in r["sensitivities"] if row["analysis"].startswith("Survivors"))
    assert not survivors["available"] and "fewer than 30" in survivors["note"]  # CPC 3 is small
    out = Paths.from_config(c).stats_dir / "discovery"
    pd_ = json.loads((out / "plot_data.json").read_text())
    assert problems(pd_) == []
    text = (out / "results.json").read_text()
    assert "SYN0" not in text and "NaN" not in text  # aggregates only


def test_stage9_does_not_credit_an_effect_that_runs_through_a_classical_measure(cfg_pilot):
    c = write_cohort(cfg_pilot, effect="classical", size=0.8, seed=2)
    r = run_subset(c, "discovery", fit_frozen=True)
    assert r["primary"]["p"] < 0.05  # the readout does differ by group ...
    assert r["incremental"]["p"] > 0.05  # ... but only through bm_clustering


def test_stage9_null_cohort_and_plots_and_export(cfg_pilot, tmp_path):
    c = write_cohort(cfg_pilot, effect="none", seed=3)
    r = run_subset(c, "discovery", fit_frozen=True)
    assert r["primary"]["p"] > 0.05 and r["incremental"]["p"] > 0.05
    # signal quality (2026-12-14): spline adjusters in M0, capped and stratified sensitivities,
    # binned summaries and the population loss per group
    assert [a for a in r["adjusters"] if a.startswith("nu_edge_reliability")] and all(
        not a.endswith("rcs0") for a in r["adjusters"] if a.startswith("bm_amplitude"))
    rows = {row["analysis"]: row for row in r["sensitivities"]}
    capped = next(k for k in rows if k.startswith("Reliability capped"))
    assert rows[capped]["available"] and "had noise added" in rows[capped]["note"]
    assert rows["Permutation strata x reliability tertiles"]["available"]
    fixed = next((k for k in rows if k.startswith("Window mean over the fixed")), None)
    assert fixed is None or rows[fixed]["available"]  # only for a window-mean primary readout
    sq = r["signal_quality"]
    assert set(sq) == {"nu_edge_reliability", "bm_amplitude"} and len(sq["bm_amplitude"]["bins"]) == 5
    assert sum(b["n"] for b in sq["nu_edge_reliability"]["bins"]) == r["primary"]["n"]
    pl = r["population_loss"]
    assert sum(pl["loaded"].values()) == sum(pl["inside"].values()) + sum(pl["outside"].values())
    out = Paths.from_config(c).stats_dir / "discovery"
    res = draw_all(out / "plot_data.json", tmp_path / "plots")
    assert res["skipped"] == {}
    ex = export(c, "discovery")
    assert {p.name for p in ex.iterdir()} == {"results.json", "plot_data.json", "MANIFEST.txt"}
    assert '"df": 1' in (ex / "results.json").read_text()  # design constants are not masked


def test_confirmatory_mode_applies_holm_and_pca_reduction_is_frozen(cfg_pilot):
    c = write_cohort(cfg_pilot, effect="unique", seed=4)
    c = c.__class__(**{**c.__dict__, "decisions": c.decisions.override(
        aim2_mode="confirmatory", comparator_reduction="pca90")})  # fmt: skip
    r = run_subset(c, "discovery", fit_frozen=True)
    assert r["family"]["method"] == "holm" and set(r["family"]["p_adjusted"]) == {
        "primary",
        "incremental",
    }
    assert (Paths.from_config(c).stats_dir / "discovery" / "frozen_comparators.json").exists()
    assert r["incremental"]["comparator_columns"] < 12


def test_confirmation_needs_locks_and_runs_once(cfg):
    c = write_cohort(cfg, effect="unique", seed=6)
    with pytest.raises(DecisionNotLocked):  # not locked: refuses before anything runs
        run_confirmation(c)
    assert not Paths.from_config(c).confirmation_lock.exists()
    for name in c.decisions.names:
        value = DECISIONS.get(name, c.decisions._spec[name].get("proposed"))
        c.decisions.lock(name, value, rationale="test")
    run_confirmation(c)
    assert (Paths.from_config(c).stats_dir / "confirmation" / "results.json").exists()
    with pytest.raises(ConfirmationAlreadyRun):
        run_confirmation(c)
