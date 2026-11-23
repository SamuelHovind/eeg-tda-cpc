import numpy as np
import pytest

from eegtda.config import ClassificationCfg
from eegtda.stats import classification as C

SETTINGS = ClassificationCfg(
    models=["logistic"], n_splits=4, n_repeats=2, inner_splits=3, n_pca_grid=[2, 4], n_null=6, specificity=0.95
)


def _data(informative: bool, redundant: bool = False, n=240, seed=0):
    rng = np.random.default_rng(seed)
    bench = rng.standard_normal((n, 4))
    signal = bench[:, 0] + 0.8 * rng.standard_normal(n)  # benchmarks carry real signal about y
    extra = rng.standard_normal(n)
    latent = signal + (1.5 * extra if informative else 0.0)
    y = (latent + 0.5 * rng.standard_normal(n) > 0).astype(int)
    topo = rng.standard_normal((n, 10)) * 0.5
    topo[:, 0] += extra if informative else 0.0  # topology carries what benchmarks lack
    if redundant:
        topo[:, 1] += bench[:, 0]  # topology just re-expresses a benchmark
    cpc = np.where(y == 1, rng.integers(3, 6, n), rng.integers(1, 3, n))
    layout = rng.choice(["A", "B", "C"], n)
    return C.FeatureBlocks(bench, topo), y, cpc, layout


def test_pipeline_has_no_leakage_under_permuted_labels():
    blocks, y, cpc, layout = _data(informative=False, seed=1)
    out = C.label_permutation_check(blocks, y, None, SETTINGS, "logistic", 0, 1, n_draws=4)
    for w in C.FEATURE_SETS:
        assert abs(out[w]["mean"] - 0.5) < 0.07


def test_topology_that_adds_information_raises_auroc_beyond_benchmarks():
    blocks, y, cpc, layout = _data(informative=True, seed=2)
    res = C.run_classification(blocks, y, cpc, None, layout, SETTINGS, 100, 0.05, 0)
    m = res["models"]["logistic"]
    delta = m["delta_auroc_combined_minus_benchmarks"]
    assert delta["estimate"] > 0.03 and delta["ci"][0] > 0
    assert m["auroc"]["combined"]["averaged_scores"] > m["auroc"]["benchmarks"]["averaged_scores"]
    assert res["shuffled_topology_null"]["p"] < 0.3
    assert m["spearman_with_cpc"]["combined"] > 0.3
    assert res["leave_one_layout_out"]["available"]


def test_redundant_topology_adds_nothing():
    blocks, y, cpc, layout = _data(informative=False, redundant=True, seed=3)
    res = C.run_classification(blocks, y, cpc, None, layout, SETTINGS, 100, 0.05, 0)
    delta = res["models"]["logistic"]["delta_auroc_combined_minus_benchmarks"]
    assert delta["ci"][0] < 0.02 and delta["estimate"] < 0.05
    assert res["shuffled_topology_null"]["p"] > 0.1


def test_shared_folds_make_feature_sets_paired():
    blocks, y, *_ = _data(informative=True, seed=4)
    splits = C.make_splits(y, SETTINGS, 0)
    assert len(splits) == SETTINGS.n_splits * SETTINGS.n_repeats
    oof = C.out_of_fold_scores(blocks, y, "combined", "logistic", SETTINGS, splits, 0)
    assert oof.shape == (SETTINGS.n_repeats, len(y)) and not np.isnan(oof).any()
    for r in range(SETTINGS.n_repeats):  # every patient is held out exactly once per repeat
        tests = np.concatenate([te for _, te in splits[r * 4 : (r + 1) * 4]])
        assert np.array_equal(np.sort(tests), np.arange(len(y)))
    again = C.out_of_fold_scores(blocks, y, "combined", "logistic", SETTINGS, splits, 0)
    np.testing.assert_allclose(oof, again)  # deterministic


def test_shuffle_within_neighbourhoods_exchanges_rows_only_between_similar_patients():
    rng = np.random.default_rng(0)
    n = 200
    bench = np.vstack([rng.standard_normal((n // 2, 3)), rng.standard_normal((n // 2, 3)) + 20.0])
    topo = np.arange(n, dtype=float)[:, None] * np.ones((1, 2))
    out = C.shuffle_within_benchmark_neighbourhoods(topo, bench, 25, rng)
    assert sorted(out[:, 0]) == sorted(topo[:, 0])  # a permutation of rows
    assert set(out[: n // 2, 0]) == set(topo[: n // 2, 0])  # never crosses the two far-apart groups
    assert not np.array_equal(out, topo)


def test_sensitivity_at_specificity_and_validation():
    y = np.array([0] * 100 + [1] * 100)
    score = np.r_[np.linspace(0, 1, 100), np.linspace(0.5, 1.5, 100)]
    s = C.sensitivity_at_specificity(y, score, 0.95)
    assert 0.5 < s < 0.7
    with pytest.raises(ValueError, match="fewer than n_splits"):
        C.make_splits(np.array([0] * 50 + [1] * 2), SETTINGS, 0)
    with pytest.raises(ValueError):
        C.make_pipeline("topology", "nonsense", SETTINGS, 2, 5, 100, 0)


def test_leave_one_layout_out_reports_unavailable_when_layouts_too_small():
    blocks, y, cpc, _ = _data(informative=True, seed=5)
    tiny = np.array(["A"] * len(y))
    res = C.leave_one_layout_out(blocks, y, tiny, SETTINGS, "logistic", 0, 1)
    assert res["available"] is False
