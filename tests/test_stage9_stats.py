"""Stage 9 -> Stage 11: the cohort table is rebuilt from the patient rows, nu_ columns enter only as
named covariates, bm_ columns are the comparators, incomplete rows are dropped and counted."""

import numpy as np
import pandas as pd
import pytest

from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.stats.inputs import load_stats_data

from .synth_stats import make_cohort
from .test_stage11 import LOCKS, _small


@pytest.fixture
def stage9_project(cfg: Config):
    cfg = _small(cfg)
    d = make_cohort("shape", n_per_cpc=12, n_pts=60, seed=5, strength=1.4)
    paths = Paths.from_config(cfg)
    paths.cohort_dir.mkdir(parents=True, exist_ok=True)
    ids = list(d.patient_ids)
    pd.DataFrame({"patient_id": ids, "subset": "discovery"}).to_parquet(paths.split_table)
    pd.DataFrame({"patient_id": ids, "cpc": d.cpc.astype(float)}).to_parquet(paths.outcomes_table)
    sex = np.where(d.covariates["sex_M"].to_numpy() == 1, "M", "F")
    pd.DataFrame({"patient_id": ids, "sex": sex}).to_parquet(paths.patients_table)
    pd.DataFrame(
        {"patient_id": ids, "edf_sequence": 0, "file_order": 0, "layout_id": d.layout, "analysed": True}
    ).to_parquet(paths.recordings_table)
    rng = np.random.default_rng(0)
    for i, pid in enumerate(ids):
        paths.ensure(paths.topology(pid))
        np.savez(paths.topology(pid), **{k: v[i] for k, v in d.curves.items()})
        row = {
            "patient_id": pid,
            "nu_recorded_min": 20.0 + i,
            "nu_edge_noise_sd": 0.02 + 0.001 * i,
            "nu_day": 1.0,
        }
        row.update({f"bm_{c}": float(v) for c, v in d.benchmarks.iloc[i].items()})
        row["bm_spectral_entropy"] = np.nan if i == 3 else float(rng.uniform(0.5, 0.9))
        paths.ensure(paths.patient_benchmarks(pid))
        pd.DataFrame([row]).to_parquet(paths.patient_benchmarks(pid), index=False)
    locks = {**LOCKS, "covariate_set": ["sex", "nu_edge_noise_sd", "nu_age_not_there"]}
    for name in cfg.decisions.names:
        cfg.decisions.lock(name, locks.get(name, 1), "test")
    return cfg, d, paths, ids


def test_stage11_reads_stage9_rows(stage9_project):
    cfg, d, paths, ids = stage9_project
    data = load_stats_data(cfg, "discovery")
    assert paths.benchmarks_table.exists()  # rebuilt from the patient rows
    assert data.n == len(ids) - 1 and data.meta["n_incomplete_benchmarks"] == 1  # the NaN row
    assert ids[3] not in set(data.patient_ids)
    assert list(data.covariates.columns) == ["sex_M", "nu_edge_noise_sd"]
    assert all(c.startswith("bm_") for c in data.benchmarks.columns)
    assert "bm_spectral_entropy" in data.benchmarks.columns
    assert data.meta["nuisance_unused"] == ["nu_day", "nu_recorded_min"]
    assert data.meta["covariates_missing"] == ["nu_age_not_there"]
    assert data.meta["n_without_benchmarks"] == 0
    # rows stay aligned: curves, outcome and covariates are for the same patients
    assert data.curves[next(iter(data.curves))].shape[0] == data.n == len(data.cpc)
    pid = str(data.patient_ids[5])
    noise = pd.read_parquet(paths.patient_benchmarks(pid))["nu_edge_noise_sd"].iloc[0]
    assert data.covariates.loc[pid, "nu_edge_noise_sd"] == pytest.approx(noise)


def test_stage11_counts_patients_without_a_stage9_row(stage9_project):
    cfg, d, paths, ids = stage9_project
    paths.patient_benchmarks(ids[0]).unlink()
    data = load_stats_data(cfg, "discovery")
    assert data.meta["n_without_benchmarks"] == 1 and data.n == len(ids) - 2
