import numpy as np
import pytest

from eegtda.stats.curves import (
    bootstrap_bands,
    curve_association_test,
    difference_curve,
    group_labels,
    group_mean_curves,
    holm,
    permutation_chunks,
)


def _curves(n=240, g=40, seed=0):
    rng = np.random.default_rng(seed)
    cpc = rng.integers(1, 6, n)
    x = rng.standard_normal((n, 1, g)).cumsum(axis=2) * 0.2  # smooth-ish random curves
    return cpc, x, rng


def test_permutations_stay_within_strata():
    rng = np.random.default_rng(0)
    y = np.arange(12)
    strata = np.array(list("aaaabbbbcccc"))
    for yp in permutation_chunks(y, strata, 50, rng, chunk=20):
        for s in "abc":
            idx = np.flatnonzero(strata == s)
            assert set(yp[:, idx].ravel()) == set(y[idx])
            assert np.all(np.sort(yp[:, idx], axis=1) == np.sort(y[idx]))


def test_permutation_chunks_total_rows():
    rng = np.random.default_rng(0)
    rows = sum(len(c) for c in permutation_chunks(np.arange(10), None, 1234, rng, chunk=500))
    assert rows == 1234


def test_group_means_and_difference():
    cpc = np.array([1, 1, 5, 5])
    x = np.arange(4, dtype=float)[:, None, None] * np.ones((4, 1, 3))
    masks = group_labels(cpc, {"low": [1], "high": [5]})
    means = group_mean_curves(x, masks)
    assert means["low"][0, 0] == pytest.approx(0.5) and means["high"][0, 0] == pytest.approx(2.5)
    np.testing.assert_allclose(difference_curve(x, masks["high"], masks["low"]), 2.0)


def test_bootstrap_band_contains_mean_and_narrows_with_n():
    rng = np.random.default_rng(1)
    widths = []
    for n in (40, 400):
        x = rng.standard_normal((n, 1, 5))
        b = bootstrap_bands(x, {"all": np.ones(n, bool)}, 400, 0.05, rng)["all"]
        assert np.all(b["lo"] <= b["mean"]) and np.all(b["mean"] <= b["hi"])
        widths.append(float(np.mean(b["hi"] - b["lo"])))
    assert widths[1] < widths[0] / 2


def test_null_curves_are_not_significant():
    ps = []
    for seed in range(8):
        cpc, x, rng = _curves(seed=seed)
        ps.append(curve_association_test(x, cpc.astype(float), None, 299, 0.05, rng)["p_global"])
    assert np.mean(np.array(ps) < 0.05) <= 0.25  # nominal 5 %; loose for 8 draws
    assert np.mean(ps) > 0.25


def test_planted_effect_is_found_where_it_was_planted():
    cpc, x, rng = _curves()
    x[:, 0, 10:16] += 0.5 * (cpc[:, None] - 3)
    grid = np.linspace(0, 1.6, x.shape[2])
    res = curve_association_test(x, cpc.astype(float), None, 499, 0.05, rng, grid)
    assert res["p_global"] < 0.01
    inside = res["significant"][0, 10:16].mean()
    outside = np.delete(res["significant"][0], np.arange(10, 16)).mean()
    assert inside > 0.8 and outside < 0.15
    assert res["intervals"] and res["intervals"][0]["start"] >= grid[8]
    assert res["intervals"][0]["stop"] <= grid[18]


def test_binary_contrast_with_mask_and_constant_columns():
    cpc, x, rng = _curves()
    x[:, 0, :5] = 1.0  # constant columns carry no information
    x[:, 0, 20:25] += 1.0 * (cpc[:, None] >= 3)
    y = (cpc >= 3).astype(float)
    res = curve_association_test(x, y, None, 299, 0.05, rng, mask=cpc != 3)
    assert res["n"] == int((cpc != 3).sum())
    assert res["p_global"] < 0.01
    assert not res["significant"][0, :5].any() and np.all(res["p_adj"][0, :5] == 1.0)


def test_stratified_test_does_not_manufacture_effect_from_strata_mix():
    rng = np.random.default_rng(3)
    n = 400
    stratum = rng.integers(0, 2, n)
    cpc = np.where(stratum == 1, rng.integers(3, 6, n), rng.integers(1, 4, n))  # outcome depends on stratum
    x = rng.standard_normal((n, 1, 10)) + 2.0 * stratum[:, None, None]  # curves depend on stratum only
    naive = curve_association_test(x, cpc.astype(float), None, 299, 0.05, rng)["p_global"]
    strat = curve_association_test(x, cpc.astype(float), stratum.astype(str), 299, 0.05, rng)["p_global"]
    assert naive < 0.01 and strat > 0.05


def test_validation_errors():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        curve_association_test(np.ones((4, 1, 3)), np.arange(4.0), None, 10, 0.05, rng)
    with pytest.raises(ValueError):
        curve_association_test(rng.standard_normal((20, 1, 3)), np.ones(20), None, 10, 0.05, rng)


def test_holm():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)
    assert all(v <= 1 for v in adj.values())
