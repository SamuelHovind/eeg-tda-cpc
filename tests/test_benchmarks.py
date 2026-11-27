"""Stage 6 (pipeline v2): nuisance covariates on the windows Stage 4 used, and the collect step."""

import json

import numpy as np
import pandas as pd
import pytest

from eegtda.benchmarks import graph_measures as gm
from eegtda.benchmarks import patient_level as pl
from eegtda.benchmarks import stage as stage6
from eegtda.connectivity import stage as stage3
from eegtda.paths import Paths
from eegtda.topology import graph_topology as gt
from eegtda.topology import stage as stage4

from .test_stage3 import _cfg, _dataset


@pytest.fixture
def through_stage4(cfg_pilot, tmp_path, monkeypatch):
    """6 min recording (one artifact window), Stages 1-3, then Stage 4 with 4 windows per patient."""
    monkeypatch.setattr(
        stage4,
        "_null",
        lambda *x: gt.rank_null(19, np.array(x[1]), x[2], n_orders=100, seed=1, ranking=x[5]),
    )
    c = _cfg(_dataset(tmp_path, cfg_pilot), analysis_minutes=4)
    stage3.run(c, "P1")
    stage4.run(c, "P1")
    return c, Paths.from_config(c)


def test_edge_noise_sd():
    z = np.random.default_rng(0).uniform(0, 1, (5, 171))
    assert pl.edge_noise_sd(np.stack([z, z], axis=1)) == 0.0
    # halves z + d and z - d: (2d)^2 / 4 = d^2, so the SD is d
    assert pl.edge_noise_sd(np.stack([z + 0.03, z - 0.03], axis=1)) == pytest.approx(0.03)
    with pytest.raises(ValueError):
        pl.edge_noise_sd(np.full((2, 2, 171), np.nan))
    with pytest.raises(ValueError):
        pl.edge_noise_sd(z)


def test_recorded_minutes_prefers_the_sidecar():
    rec = pd.DataFrame(
        {
            "recording_id": ["A", "B", "C"],
            "json_duration_s": [600.0, np.nan, 60.0],
            "edf_duration_s": [1.0, 300.0, 60.0],
        }
    )
    assert pl.recorded_minutes(rec, {"A", "B"}) == pytest.approx(
        15.0
    )  # 600 s sidecar + 300 s EDF fallback
    assert pl.recorded_minutes(rec, set()) == 0.0


def test_stage6_nuisance_covariates_on_the_stage4_windows(through_stage4):
    c, paths = through_stage4
    stage6.run(c, "P1")
    row = pd.read_parquet(paths.patient_benchmarks("P1"))
    assert (
        list(row.columns)
        == ["patient_id", *pl.NUISANCE_COLUMNS, *pl.benchmark_columns(["theta_alpha", "delta"])]
        and len(row) == 1
    )
    r = row.iloc[0]
    assert r["nu_recorded_min"] == pytest.approx(6.0)  # one 360 s file
    assert r["nu_frac_unusable"] == pytest.approx(1 / 6)  # the 120-180 s window has the artifact
    assert r["nu_day"] == 1.0
    # noise from exactly the 4 windows Stage 4 selected
    with np.load(paths.topology("P1")) as t, np.load(paths.connectivity("P1")) as cn:
        sel = t["selected_window_id"]
        rows = [int(np.flatnonzero(cn["window_id"] == w)[0]) for w in sel]
        h = cn["z_theta_alpha_halves"][rows]
    assert sel.size == 4
    assert r["nu_edge_noise_sd"] == pytest.approx(np.sqrt(np.mean((h[:, 0] - h[:, 1]) ** 2) / 4))
    assert 0.005 < r["nu_edge_noise_sd"] < 0.2


def test_stage6_follows_a_stage4_exclusion(through_stage4, monkeypatch):
    c, paths = through_stage4
    c = _cfg(c, analysis_minutes=6)  # only 5 usable windows: Stage 4 excludes the patient
    stage4.run(c, "P1")
    stage6.run(c, "P1")
    assert not paths.patient_benchmarks("P1").exists()
    marker = json.loads(paths.patient_benchmarks("P1").with_suffix(".excluded.json").read_text())
    assert marker == {"usable_windows": 5, "required": 6}


def test_stage6_needs_stage4(cfg_pilot):
    with pytest.raises(FileNotFoundError, match="run Stage 4 first"):
        stage6.run(cfg_pilot, "nobody")


def test_collect_builds_the_cohort_table(through_stage4):
    c, paths = through_stage4
    stage6.run(c, "P1")
    extra = pd.read_parquet(paths.patient_benchmarks("P1")).assign(patient_id="P0")
    extra.to_parquet(paths.patient_benchmarks("P0"), index=False)
    table = stage6.collect(c)
    assert table["patient_id"].tolist() == ["P0", "P1"]
    assert pd.read_parquet(paths.benchmarks_table).equals(table)
    extra.assign(patient_id="P1").to_parquet(paths.patient_benchmarks("P2"), index=False)
    with pytest.raises(ValueError, match="duplicate"):
        stage6.collect(c)


def test_collect_without_rows(cfg_pilot):
    with pytest.raises(FileNotFoundError):
        stage6.collect(cfg_pilot)


# ---- graph measures --------------------------------------------------------------------------------
def _ring(n=19, w=1.0):
    a = np.zeros((n, n))
    for i in range(n):
        a[i, (i + 1) % n] = a[(i + 1) % n, i] = w
    return a


def test_graph_measures_on_known_graphs():
    full = np.full((19, 19), 0.3)
    np.fill_diagonal(full, 0)
    assert gm.clustering_coefficient(full) == pytest.approx(1.0)
    assert gm.characteristic_path_length(full) == pytest.approx(
        1 / 0.3
    )  # every path is the direct edge
    ring = _ring()
    assert gm.clustering_coefficient(ring) == 0.0
    assert gm.characteristic_path_length(ring) == pytest.approx(5.0)  # distances 1..9, twice each
    assert gm.global_efficiency(full) == pytest.approx(0.3)
    assert gm.global_efficiency(ring) == pytest.approx(2 * sum(1 / k for k in range(1, 10)) / 18)
    assert gm.global_efficiency(np.zeros((19, 19))) == 0.0
    assert gm.clustering_coefficient(np.zeros((19, 19))) == 0.0
    assert np.isnan(gm.characteristic_path_length(np.zeros((19, 19))))
    iso = full.copy()
    iso[0, :] = iso[:, 0] = 0.0  # an isolated electrode: its pairs are left out, as in BCT
    assert gm.characteristic_path_length(iso) == pytest.approx(1 / 0.3)
    # efficiency counts the isolated electrode's 36 ordered pairs as 0 instead of leaving them out
    assert gm.global_efficiency(iso) == pytest.approx(0.3 * (342 - 36) / 342)


def test_graph_measures_scale_and_relays():
    rng = np.random.default_rng(4)
    w = np.triu(rng.uniform(0.01, 0.4, (19, 19)), 1)
    w = w + w.T
    # clustering is invariant to scaling all weights; path length scales with 1 / factor
    assert gm.clustering_coefficient(0.5 * w) == pytest.approx(gm.clustering_coefficient(w))
    assert gm.characteristic_path_length(0.5 * w) == pytest.approx(
        2 * gm.characteristic_path_length(w)
    )
    assert gm.global_efficiency(0.5 * w) == pytest.approx(0.5 * gm.global_efficiency(w))
    # with length 1/w some shortest paths go through relays, so path length is not just 1/mean(w)
    d = gm.shortest_paths(w)
    off = ~np.eye(19, dtype=bool)
    assert (d[off] < 1 / w[off] - 1e-12).mean() > 0.2


def test_graph_measures_match_networkx():
    nx = pytest.importorskip("networkx")
    rng = np.random.default_rng(5)
    for _ in range(5):
        w = np.triu(np.clip(rng.normal(0.15, 0.1, (19, 19)), 0, 1), 1)
        w = w + w.T
        g = nx.from_numpy_array(w)
        for _, _, data in g.edges(data=True):
            data["length"] = 1.0 / data["weight"]
        assert gm.clustering_coefficient(w) == pytest.approx(
            np.mean(list(nx.clustering(g, weight="weight").values()))
        )
        if nx.is_connected(g):
            assert gm.characteristic_path_length(w) == pytest.approx(
                nx.average_shortest_path_length(g, weight="length")
            )


def test_weights_clip_and_refuse_unusable_windows():
    z = np.full(171, 0.2)
    z[0] = -0.05  # debiased estimate below zero: no edge
    w = gm.weights(z)
    assert w[0, 1] == 0.0 and w[0, 2] == 0.2 and np.all(np.diag(w) == 0)
    with pytest.raises(ValueError):
        gm.weights(np.full(171, np.nan))


def test_stage6_graph_benchmarks_on_the_stage4_windows(through_stage4):
    c, paths = through_stage4
    stage6.run(c, "P1")
    r = pd.read_parquet(paths.patient_benchmarks("P1")).iloc[0]
    with np.load(paths.topology("P1")) as t, np.load(paths.connectivity("P1")) as cn:
        rows = [int(np.flatnonzero(cn["window_id"] == w)[0]) for w in t["selected_window_id"]]
        z = cn["z_theta_alpha"][rows]
    per = [gm.window_graph_measures(row) for row in z]
    assert r["bm_clustering"] == pytest.approx(np.mean([p["clustering"] for p in per]))
    assert r["bm_log_path_length"] == pytest.approx(
        np.mean([np.log(p["path_length"]) for p in per])
    )
    assert r["bm_efficiency"] == pytest.approx(np.mean([p["efficiency"] for p in per]))
    assert 0 < r["bm_clustering"] < 1 and r["bm_log_path_length"] > 0 and 0 < r["bm_efficiency"] < 1
    # mean dwPLI^2 as estimated (unclipped) = Stage 3's per-window mean over the same windows
    t = pd.read_parquet(paths.windows("P1")).set_index("window_id")
    with np.load(paths.topology("P1")) as topo:
        sel = topo["selected_window_id"]
    assert r["bm_mean_dwpli"] == pytest.approx(z.mean())
    assert r["bm_mean_dwpli"] == pytest.approx(t.loc[sel, "mean_dwpli_theta_alpha"].mean())


# ---- quantitative EEG comparators ---------------------------------------------------------------------
def test_window_table_benchmarks_skip_a_band_only_where_it_is_missing():
    sel = pd.DataFrame(
        {
            "amplitude_uv": [10.0, 20.0, 30.0],
            "suppression_fraction": [0.0, 0.5, 0.1],
            "band_power_rel_theta_alpha": [0.6, 0.5, 0.4],
            "band_power_rel_delta": [0.2, np.nan, 0.4],  # unusable for delta in the 2nd window
        }
    )
    sel["spectral_entropy"] = [0.6, 0.7, 0.8]
    out = pl.window_table_benchmarks(sel, ("theta_alpha", "delta"))
    assert out == pytest.approx(
        {
            "bm_amplitude": 20.0,
            "bm_suppression": 0.2,
            "bm_rel_theta_alpha": 0.5,
            "bm_rel_delta": 0.3,
            "bm_spectral_entropy": 0.7,
        }
    )
    sel["band_power_rel_delta"] = np.nan
    assert np.isnan(pl.window_table_benchmarks(sel, ("theta_alpha", "delta"))["bm_rel_delta"])


def test_stage6_qeeg_benchmarks_on_the_stage4_windows(through_stage4):
    c, paths = through_stage4
    stage6.run(c, "P1")
    r = pd.read_parquet(paths.patient_benchmarks("P1")).iloc[0]
    t = pd.read_parquet(paths.windows("P1")).set_index("window_id")
    with np.load(paths.topology("P1")) as topo:
        sel = t.loc[topo["selected_window_id"]]
    assert r["bm_amplitude"] == pytest.approx(sel["amplitude_uv"].mean())
    assert r["bm_suppression"] == pytest.approx(sel["suppression_fraction"].mean())
    assert r["bm_rel_theta_alpha"] == pytest.approx(sel["band_power_rel_theta_alpha"].mean())
    assert r["bm_rel_delta"] == pytest.approx(sel["band_power_rel_delta"].mean())
    assert r["bm_spectral_entropy"] == pytest.approx(sel["spectral_entropy"].mean())
    assert 0 < r["bm_spectral_entropy"] < 1
    # the synthetic recording: continuous background with a strong alpha source
    assert r["bm_suppression"] < 0.05 and r["bm_amplitude"] > 5
    assert r["bm_rel_theta_alpha"] > r["bm_rel_delta"]
    assert row_complete(r)


def row_complete(r):
    return bool(np.isfinite(r.drop("patient_id").astype(float)).all())


def test_stage6_refuses_stale_stage3_output(through_stage4):
    c, paths = through_stage4
    t = pd.read_parquet(paths.windows("P1"))
    t.drop(columns="spectral_entropy").to_parquet(paths.windows("P1"), index=False)
    with pytest.raises(ValueError, match="rerun Stage 3"):
        stage6.run(c, "P1")


def test_log_path_length_turns_coupling_level_into_an_offset():
    rng = np.random.default_rng(3)
    w = rng.uniform(0.05, 0.6, (19, 19))
    w = (w + w.T) / 2
    np.fill_diagonal(w, 0)
    base = gm.log_path_length(w)
    assert base == pytest.approx(np.log(gm.characteristic_path_length(w)))
    for c in (0.1, 0.5, 3.0):  # 1/w lengths: L(c w) = L(w) / c
        assert gm.log_path_length(c * w) == pytest.approx(base - np.log(c))
    assert np.isnan(gm.log_path_length(np.zeros((19, 19))))
    assert "log_path_length" in gm.window_graph_measures(w[np.triu_indices(19, 1)])
