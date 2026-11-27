"""End-to-end checks of the Stage 9 analysis on synthetic cohorts with real persistence landscapes.

The three scenarios are the three possible readings of a topological difference:
  none      -> nothing is detected;
  dimension -> topology differs, but only because it tracks a classical benchmark (participation
               ratio): it must NOT be credited with incremental value;
  shape     -> topology differs at fixed spread and dimension: detected AND adds beyond benchmarks.
"""

import json

import numpy as np
import pytest

from eegtda.config import ClassificationCfg
from eegtda.stats.analysis import AnalysisSettings, get_frozen, run_analysis
from eegtda.stats.figures import plot_group_curves
from eegtda.stats.sensitivity import run_sensitivities
from tests.synth_stats import make_cohort

CLF = ClassificationCfg(models=["logistic"], n_splits=4, n_repeats=1, inner_splits=3,
                        n_pca_grid=[3, 5], n_null=4, specificity=0.95)  # fmt: skip


def _settings(scheme="ordinal_1_5", seed=1):
    return AnalysisSettings(scheme, {"h0": 1.0, "h1": 1.0}, 5, 299, 30, 10, 0.05, CLF, seed)


def _run(effect, tmp_path, full=False, seed=11):
    # 300 patients; shape strength 1.4 is detected in every seed tried (11-14), see docs/statistics.md
    d = make_cohort(effect, n_per_cpc=60, n_pts=100, seed=seed, strength=1.4)
    st = _settings()
    fr = get_frozen(d, st, "norm", "", tmp_path / "discovery", fit=True)
    res, arrays = run_analysis(d, st, fr, full=full)
    return d, st, fr, res, arrays


def test_no_effect_is_not_detected(tmp_path):
    *_, res, _ = _run("none", tmp_path)
    assert res["primary"]["joint"]["p_trend"] > 0.05
    assert res["incremental_value"]["lr_test"]["p"] > 0.05
    assert all(p > 0.05 for p in res["holm_primary_family"].values())


def test_topology_that_only_tracks_a_benchmark_gets_no_incremental_credit(tmp_path):
    *_, res, _ = _run("dimension", tmp_path)
    assert res["primary"]["joint"]["p_trend"] < 0.01  # topology differs between groups ...
    assert res["incremental_value"]["lr_test"]["p"] > 0.05  # ... but not beyond participation ratio etc.


def test_shape_difference_at_fixed_spread_is_detected_and_adds_beyond_benchmarks(tmp_path):
    d, *_, res, _ = _run("shape", tmp_path)
    assert res["primary"]["joint"]["p_trend"] < 0.01
    assert res["incremental_value"]["lr_test"]["p"] < 0.01
    assert res["incremental_value"]["partial_pseudo_r2"] > 0
    assert res["holm_primary_family"]["joint_landscape"] < 0.05
    assert res["cpc_counts"] == {1: 60, 2: 60, 3: 60, 4: 60, 5: 60}


def test_full_analysis_structure_curves_classification_and_figure(tmp_path):
    d, st, fr, res, arrays = _run("shape", tmp_path, full=True)
    assert set(res["group_curves"]) == {"landscape_h0_norm", "landscape_h1_norm", "betti_h0_norm", "betti_h1_norm"}
    entries = [t["contrast_1-2_vs_3-5"] for t in res["group_curves"].values()]
    assert min(e["p_global"] for e in entries) < 0.01  # the planted difference is visible in the curves
    assert any(e["intervals"] for e in entries)  # ... and localised to scales
    clf = res["classification"]
    assert clf["outcome_scheme"] == "1-2_vs_3-5" and clf["primary_model"] == "logistic"
    assert {"benchmarks", "topology", "combined"} <= set(clf["models"]["logistic"]["auroc"])
    assert clf["label_permutation"]["benchmarks"]["n"] > 0
    json.dumps(res, default=float)  # results must be serialisable
    png = plot_group_curves(arrays, "landscape_h0_norm", tmp_path / "fig.png")
    assert png.exists() and png.stat().st_size > 5_000


def test_binary_scheme_and_missing_category_handling(tmp_path):
    d = make_cohort("shape", n_per_cpc=40, n_pts=100, seed=5, strength=1.4)
    st = _settings("1-2_vs_4-5")
    fr = get_frozen(d, st, "norm", "", tmp_path / "discovery", fit=True)
    res, _ = run_analysis(d, st, fr, full=False)
    assert res["n_patients"] == 4 * 40 and 3 not in res["cpc_counts"]  # CPC 3 excluded by the scheme
    assert res["primary"]["joint"]["p_trend"] < 0.05


def test_confirmation_uses_frozen_discovery_features_and_never_refits(tmp_path):
    disc = make_cohort("shape", n_per_cpc=30, n_pts=80, seed=21)
    conf = make_cohort("shape", n_per_cpc=30, n_pts=80, seed=22)
    st = _settings()
    frozen = get_frozen(disc, st, "norm", "", tmp_path / "discovery", fit=True)
    loaded = get_frozen(conf, st, "norm", "", tmp_path / "discovery", fit=False)
    assert loaded.scales == frozen.scales
    np.testing.assert_allclose(loaded.projector.components, frozen.projector.components)
    with pytest.raises(FileNotFoundError, match="discovery"):
        get_frozen(conf, st, "norm", "", tmp_path / "elsewhere", fit=False)


def test_sensitivities_report_unavailable_variants_with_reasons(tmp_path):
    d = make_cohort("shape", n_per_cpc=30, n_pts=80, seed=9)
    st = _settings()
    get_frozen(d, st, "norm", "", tmp_path / "discovery", fit=True)
    out = run_sensitivities(d, st, tmp_path / "discovery", fit=True)
    assert out["cpc_1_2_vs_4_5"]["available"] and out["cpc_1_2_vs_4_5"]["outcome_scheme"] == "1-2_vs_4-5"
    assert out["cpc_1_2_vs_4_5"]["n_patients"] == 120
    for name in ("continuous_background_only", "occupancy_equalized", "raw_scale_landscapes", "gaussian_null",
                 "alternative_window_length", "alternative_band"):  # fmt: skip
        assert out[name]["available"] is False and "not computed" in out[name]["reason"]
    assert "cause_of_death" in out["exclude_non_neurological_cpc5"]["reason"]
