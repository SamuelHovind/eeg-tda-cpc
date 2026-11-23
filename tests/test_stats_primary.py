import numpy as np
import pandas as pd
import pytest

from eegtda.stats.frozen import (
    FrozenFeatures,
    block_scale,
    combine_blocks,
    fit_block_scales,
    fit_projector,
)
from eegtda.stats.incremental import incremental_value
from eegtda.stats.models import fit_outcome_model, lr_test
from eegtda.stats.primary import joint_landscape_test, ordinal_landscape_model

SC = {"h0": 1.0, "h1": 1.0}
W = {"h0": 1.0, "h1": 1.0}


def _blocks(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return rng, rng.integers(1, 6, n), {"h0": rng.standard_normal((n, 15)), "h1": rng.standard_normal((n, 15))}


def test_block_scale_and_combination_weights():
    rng = np.random.default_rng(0)
    b = {"h0": rng.standard_normal((200, 10)) * 3, "h1": rng.standard_normal((200, 10)) * 0.2}
    sc = fit_block_scales(b)
    x = combine_blocks(b, sc, {"h0": 1.0, "h1": 1.0})
    v0, v1 = x[:, :10].var(axis=0, ddof=1).sum(), x[:, 10:].var(axis=0, ddof=1).sum()
    assert v0 == pytest.approx(1.0) and v1 == pytest.approx(1.0)
    x4 = combine_blocks(b, sc, {"h0": 4.0, "h1": 1.0})
    assert x4[:, :10].var(axis=0, ddof=1).sum() == pytest.approx(4.0)
    with pytest.raises(KeyError):
        combine_blocks(b, sc, {"h0": 1.0})
    with pytest.raises(ValueError):
        block_scale(np.ones((10, 3)))


def test_projector_roundtrip_and_frozen_io(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((80, 12)) @ rng.standard_normal((12, 12))
    proj = fit_projector(x, 4)
    assert proj.n_components == 4 and np.all(np.diff(proj.explained_variance) <= 0)
    np.testing.assert_allclose(np.cov(proj.transform(x).T).diagonal(), proj.explained_variance, rtol=1e-8)
    fz = FrozenFeatures({"h0": 2.0, "h1": 3.0}, {"h0": 1.0, "h1": 0.5}, proj)
    fz.save(tmp_path / "f" / "frozen_norm")
    back = FrozenFeatures.load(tmp_path / "f" / "frozen_norm")
    assert back.scales == fz.scales and back.weights == fz.weights
    np.testing.assert_allclose(back.projector.transform(x), proj.transform(x))
    with pytest.raises(FileNotFoundError, match="discovery"):
        FrozenFeatures.load(tmp_path / "nowhere" / "frozen_norm")


def test_joint_test_null_and_planted_effect():
    rng, cpc, blocks = _blocks()
    null = joint_landscape_test(blocks, cpc, None, 499, rng, SC, W)
    assert null["joint"]["p_trend"] > 0.05 and null["joint"]["r2_trend"] < 0.02
    planted = {"h0": blocks["h0"], "h1": blocks["h1"] + 0.3 * (cpc[:, None] - 3)}
    res = joint_landscape_test(planted, cpc, None, 499, rng, SC, W)
    assert res["joint"]["p_trend"] < 0.01 and res["h1"]["p_trend"] < 0.01
    assert res["h0"]["p_trend"] > 0.01  # the effect is only in H1
    assert res["h1"]["r2_trend"] > res["joint"]["r2_trend"] > res["h0"]["r2_trend"]


def test_anova_catches_non_monotone_difference_that_trend_misses():
    rng, cpc, blocks = _blocks(400, seed=2)
    bump = (cpc == 3).astype(float)[:, None]  # only CPC 3 differs: not a linear trend
    blocks = {"h0": blocks["h0"] + 1.0 * bump, "h1": blocks["h1"]}
    res = joint_landscape_test(blocks, cpc, None, 499, rng, SC, W)
    assert res["joint"]["p_anova"] < 0.01 and res["joint"]["p_trend"] > 0.01


def test_joint_test_respects_strata_and_validates():
    rng = np.random.default_rng(4)
    n = 400
    stratum = rng.integers(0, 2, n)
    cpc = np.where(stratum == 1, rng.integers(3, 6, n), rng.integers(1, 4, n))
    blocks = {"h0": rng.standard_normal((n, 8)) + 1.5 * stratum[:, None], "h1": rng.standard_normal((n, 8))}
    assert joint_landscape_test(blocks, cpc, None, 299, rng, SC, W)["joint"]["p_trend"] < 0.01
    assert joint_landscape_test(blocks, cpc, stratum.astype(str), 299, rng, SC, W)["joint"]["p_trend"] > 0.05
    with pytest.raises(ValueError):
        joint_landscape_test(blocks, np.ones(n), None, 10, rng, SC, W)


def test_models_recover_effect_and_nested_lr_guard():
    rng = np.random.default_rng(0)
    n = 600
    x = rng.standard_normal((n, 2))
    latent = 1.2 * x[:, 0] + rng.logistic(size=n)
    ordinal_y = np.digitize(latent, [-1.5, -0.5, 0.5, 1.5]) + 1
    full = fit_outcome_model(ordinal_y, pd.DataFrame(x, columns=["a", "b"]), True)
    reduced = fit_outcome_model(ordinal_y, pd.DataFrame(x[:, 1:], columns=["b"]), True)
    assert full.converged and 0.9 < full.coef[0] < 1.5 and abs(full.coef[1]) < 0.3
    lr = lr_test(full, reduced)
    assert lr["ok"] and lr["p"] < 1e-6 and lr["df"] == 1 and lr["delta_ll"] > 0
    binary = (ordinal_y >= 3).astype(int)
    fb = fit_outcome_model(binary, pd.DataFrame(x, columns=["a", "b"]), False)
    assert fb.coef[0] > 0.5
    null = fit_outcome_model(binary, None, False)
    assert null.k == 0 and null.ll == pytest.approx(null.null_ll)
    with pytest.raises(ValueError):
        lr_test(reduced, full)


def test_ordinal_model_on_pcs_detects_planted_effect():
    rng, cpc, blocks = _blocks(400, seed=5)
    blocks = {"h0": blocks["h0"] + 0.4 * (cpc[:, None] - 3), "h1": blocks["h1"]}
    sc = fit_block_scales(blocks)
    proj = fit_projector(combine_blocks(blocks, sc, W), 4)
    cov = pd.DataFrame({"male": rng.integers(0, 2, len(cpc)).astype(float)})
    res = ordinal_landscape_model(blocks, cpc, cov, proj, sc, W, ordinal=True)
    assert res["converged"] and res["lr_test"]["p"] < 1e-6 and "PC1" in res["coefficients"]
    assert res["lr_test"]["df"] == 4


def test_incremental_value_redundant_vs_informative_topology():
    rng = np.random.default_rng(7)
    n = 500
    bench = pd.DataFrame({"spread": rng.standard_normal(n), "pr": rng.standard_normal(n)})
    cov = pd.DataFrame({"male": rng.integers(0, 2, n).astype(float)})
    latent = 1.0 * bench["spread"].to_numpy() + rng.logistic(size=n)
    y = np.digitize(latent, [-1.5, -0.5, 0.5, 1.5]) + 1
    redundant = pd.DataFrame({"PC1": bench["spread"] + 0.3 * rng.standard_normal(n), "PC2": rng.standard_normal(n)})
    r = incremental_value(bench, redundant, y, cov, True, 0, 0.05, rng)
    assert r["converged"] and r["lr_test"]["p"] > 0.01
    extra = rng.standard_normal(n)
    latent2 = latent + 1.0 * extra
    y2 = np.digitize(latent2, [-1.5, -0.5, 0.5, 1.5]) + 1
    informative = pd.DataFrame({"PC1": extra, "PC2": rng.standard_normal(n)})
    r2 = incremental_value(bench, informative, y2, cov, True, 20, 0.05, rng)
    assert r2["lr_test"]["p"] < 1e-6 and r2["partial_pseudo_r2"] > 0
    assert "bootstrap" in r2 and r2["bootstrap"]["delta_ll_ci"][0] > 0
