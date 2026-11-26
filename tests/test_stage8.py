"""Stage 8 (pipeline v2): noise-corrected window-to-window variability, and analysis_minutes."""

import json

import numpy as np
import pandas as pd
import pytest

from eegtda.connectivity import stage as stage3
from eegtda.paths import Paths
from eegtda.temporal import stage as stage8
from eegtda.temporal import variability as tv
from eegtda.topology import graph_topology as gt
from eegtda.topology import stage as stage7
from eegtda.windows.windowing import windows_for_minutes

from .test_stage3 import _cfg, _dataset

GRID = np.linspace(0.0, 1.0, 101)


@pytest.fixture
def through_stage3(cfg_pilot, tmp_path, monkeypatch):
    """6 min recording with one artifact (11 of 12 usable 30 s windows), Stages 1-3."""

    def small_null(*x):
        return gt.rank_null(19, np.array(x[1]), x[2], n_orders=100, seed=1, ranking=x[5])

    monkeypatch.setattr(stage7, "_null", small_null)
    monkeypatch.setattr(stage8, "_null", small_null)
    c = _cfg(_dataset(tmp_path, cfg_pilot), analysis_minutes=4)
    stage3.run(c, "P1")
    return c, Paths.from_config(c)


def test_windows_for_minutes(cfg_pilot):
    assert windows_for_minutes(cfg_pilot, 60) == 8 and windows_for_minutes(cfg_pilot, 30) == 16
    assert windows_for_minutes(_cfg(cfg_pilot, analysis_minutes=16), 30) == 32
    with pytest.raises(ValueError):
        windows_for_minutes(cfg_pilot, 45)
    with pytest.raises(ValueError):
        windows_for_minutes(_cfg(cfg_pilot, analysis_minutes=0), 60)


def test_corrected_sd_formula():
    v = np.array([1.0, 2.0, 3.0, 4.0])
    same = np.column_stack([v, v])
    r = tv.corrected_sd(v, same)
    assert r["noise_var"] == 0.0 and r["sd"] == pytest.approx(np.std(v, ddof=1)) == r["sd_raw"]
    d = 0.5  # halves v +- d: noise variance (2d)^2 / 4 = d^2
    r = tv.corrected_sd(v, np.column_stack([v + d, v - d]))
    assert r["noise_var"] == pytest.approx(d**2)
    assert r["sd"] == pytest.approx(np.sqrt(np.var(v, ddof=1) - d**2))
    big = tv.corrected_sd(v, np.column_stack([v + 5, v - 5]))
    assert big["sd"] == 0.0  # floored, never negative
    v2 = v.copy()
    v2[1] = np.nan  # an undefined readout is left out
    assert tv.corrected_sd(v2, np.column_stack([v2, v2]))["sd_raw"] == pytest.approx(
        np.std([1, 3, 4], ddof=1)
    )
    assert np.isnan(tv.corrected_sd(np.array([1.0]), np.array([[1.0, 1.0]]))["sd"])


def test_noise_correction_recovers_the_true_spread():
    """Synthetic readouts: true value s_w (SD tau) + estimation noise; the halves carry twice the
    noise variance and average to the full estimate. Raw SD overstates tau, corrected SD does not."""
    rng = np.random.default_rng(0)
    tau, sigma, n = 0.3, 0.5, 30
    raw, corr = [], []
    for _ in range(400):
        s = rng.normal(0, tau, n)
        e1, e2 = rng.normal(0, sigma * np.sqrt(2), (2, n))
        r = tv.corrected_sd(s + (e1 + e2) / 2, np.column_stack([s + e1, s + e2]))
        raw.append(r["sd_raw"] ** 2)
        corr.append(r["sd"] ** 2)
    assert np.mean(raw) == pytest.approx(tau**2 + sigma**2, rel=0.08)
    assert np.mean(corr) == pytest.approx(tau**2, rel=0.15)


def test_stage8_row_on_the_variability_windows(through_stage3):
    c, paths = through_stage3
    stage8.run(c, "P1")
    r = pd.read_parquet(paths.temporal("P1")).iloc[0]
    assert r["n_windows"] == 8 and r["window_s"] == 30.0  # 4 min at 30 s
    for name in tv.READOUTS:
        assert np.isfinite([r[f"sd_{name}"], r[f"sd_raw_{name}"], r[f"noise_var_{name}"]]).all()
        assert r[f"sd_{name}"] <= r[f"sd_raw_{name}"] and r[f"noise_var_{name}"] > 0
    # same seed, same windows, same row
    stage8.run(c, "P1")
    pd.testing.assert_series_equal(pd.read_parquet(paths.temporal("P1")).iloc[0], r)


def test_stage8_uses_only_usable_windows_and_excludes_short_patients(through_stage3):
    c, paths = through_stage3
    with np.load(paths.connectivity("P1")) as npz:
        assert int(npz["usable_theta_alpha_var"].sum()) == 11
    stage8.run(_cfg(c, analysis_minutes=6), "P1")  # needs 12 windows of 30 s
    assert not paths.temporal("P1").exists()
    marker = json.loads(paths.temporal("P1").with_suffix(".excluded.json").read_text())
    assert marker == {"usable_windows": 11, "required": 12}


def test_stage8_refuses_windows_cut_at_another_length(through_stage3):
    c, _ = through_stage3
    with pytest.raises(ValueError, match="rerun Stages 2 and 3"):
        stage8.run(_cfg(c, variability_window_s=60), "P1")


def test_stage7_and_stage8_share_the_minutes(through_stage3):
    c, paths = through_stage3
    stage7.run(c, "P1")
    stage8.run(c, "P1")
    with np.load(paths.topology("P1")) as t:
        n7 = int(t["n_windows"])
    n8 = int(pd.read_parquet(paths.temporal("P1"))["n_windows"].iloc[0])
    assert n7 * 60 == n8 * 30 == 4 * 60  # both cover 4 usable minutes


def test_log_path_length_variability_does_not_depend_on_the_coupling_level():
    """Same window-to-window pattern at two coupling levels: on the raw scale the SD of the path
    length grows as 1/c, on the log scale it is identical (the reason for using the log)."""
    from eegtda.benchmarks import graph_measures as gm

    rng = np.random.default_rng(5)
    iu = np.triu_indices(19, 1)
    base = rng.uniform(0.1, 0.5, iu[0].size)
    windows = [base * rng.uniform(0.7, 1.3) * rng.uniform(0.9, 1.1, base.size) for _ in range(16)]
    sds = {}
    for c in (1.0, 0.05):
        vals = np.array([gm.window_graph_measures(c * z) for z in windows], dtype=object)
        raw = np.array([v["path_length"] for v in vals])
        log = np.array([v["log_path_length"] for v in vals])
        sds[c] = (np.std(raw, ddof=1), np.std(log, ddof=1))
    assert sds[0.05][0] == pytest.approx(sds[1.0][0] / 0.05)
    assert sds[0.05][1] == pytest.approx(sds[1.0][1])
    assert "log_path_length" in tv.READOUTS and "path_length" not in tv.READOUTS
