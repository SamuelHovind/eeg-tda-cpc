"""Stage 9 (pipeline v2): nuisance covariates on the windows Stage 7 used, and the collect step."""

import json

import numpy as np
import pandas as pd
import pytest

from eegtda.benchmarks import patient_level as pl
from eegtda.benchmarks import stage as stage9
from eegtda.connectivity import stage as stage3
from eegtda.paths import Paths
from eegtda.topology import graph_topology as gt
from eegtda.topology import stage as stage7

from .test_stage3 import _cfg, _dataset


@pytest.fixture
def through_stage7(cfg_pilot, tmp_path, monkeypatch):
    """6 min recording (one artifact window), Stages 1-3, then Stage 7 with 4 windows per patient."""
    monkeypatch.setattr(
        stage7, "_null", lambda *x: gt.rank_null(19, np.array(x[1]), x[2], n_orders=100, seed=1)
    )
    c = _cfg(_dataset(tmp_path, cfg_pilot), n_windows_per_patient=4)
    stage3.run(c, "P1")
    stage7.run(c, "P1")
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


def test_stage9_nuisance_covariates_on_the_stage7_windows(through_stage7):
    c, paths = through_stage7
    stage9.run(c, "P1")
    row = pd.read_parquet(paths.patient_benchmarks("P1"))
    assert list(row.columns) == ["patient_id", *pl.NUISANCE_COLUMNS] and len(row) == 1
    r = row.iloc[0]
    assert r["nu_recorded_min"] == pytest.approx(6.0)  # one 360 s file
    assert r["nu_frac_unusable"] == pytest.approx(1 / 6)  # the 120-180 s window has the artifact
    assert r["nu_day"] == 1.0
    # noise from exactly the 4 windows Stage 7 selected
    with np.load(paths.topology("P1")) as t, np.load(paths.connectivity("P1")) as cn:
        sel = t["selected_window_id"]
        rows = [int(np.flatnonzero(cn["window_id"] == w)[0]) for w in sel]
        h = cn["z_theta_alpha_halves"][rows]
    assert sel.size == 4
    assert r["nu_edge_noise_sd"] == pytest.approx(np.sqrt(np.mean((h[:, 0] - h[:, 1]) ** 2) / 4))
    assert 0.005 < r["nu_edge_noise_sd"] < 0.2


def test_stage9_follows_a_stage7_exclusion(through_stage7, monkeypatch):
    c, paths = through_stage7
    c = _cfg(c, n_windows_per_patient=6)  # only 5 usable windows: Stage 7 excludes the patient
    stage7.run(c, "P1")
    stage9.run(c, "P1")
    assert not paths.patient_benchmarks("P1").exists()
    marker = json.loads(paths.patient_benchmarks("P1").with_suffix(".excluded.json").read_text())
    assert marker == {"usable_windows": 5, "required": 6}


def test_stage9_needs_stage7(cfg_pilot):
    with pytest.raises(FileNotFoundError, match="run Stage 7 first"):
        stage9.run(cfg_pilot, "nobody")


def test_collect_builds_the_cohort_table(through_stage7):
    c, paths = through_stage7
    stage9.run(c, "P1")
    extra = pd.read_parquet(paths.patient_benchmarks("P1")).assign(patient_id="P0")
    extra.to_parquet(paths.patient_benchmarks("P0"), index=False)
    table = stage9.collect(c)
    assert table["patient_id"].tolist() == ["P0", "P1"]
    assert pd.read_parquet(paths.benchmarks_table).equals(table)
    extra.assign(patient_id="P1").to_parquet(paths.patient_benchmarks("P2"), index=False)
    with pytest.raises(ValueError, match="duplicate"):
        stage9.collect(c)


def test_collect_without_rows(cfg_pilot):
    with pytest.raises(FileNotFoundError):
        stage9.collect(cfg_pilot)
