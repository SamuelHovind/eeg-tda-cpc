"""Stage 11 on disk: data loading contract, discovery -> frozen features -> one-shot confirmation."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.stats.confirmation import ConfirmationAlreadyRun
from eegtda.stats.inputs import curve_key, load_stats_data, make_strata
from eegtda.stats.stage import run_confirmation, run_discovery, settings_from_config
from eegtda.utils.outcome_guard import OutcomeAccessError, outcome_blind
from tests.synth_stats import make_cohort

LOCKS = {
    "landscape_grid": {"start": 0.0, "stop": 1.6, "n_points": 80},
    "landscape_n_levels": 3,
    "use_pca": False,
    "h0_h1_weighting": {"h0": 1.0, "h1": 1.0},
    "landscape_n_components": 4,
    "outcome_coding": "ordinal_1_5",
    "covariate_set": ["sex"],
}


def _small(cfg: Config) -> Config:
    clf = dataclasses.replace(cfg.stats.classification, models=["logistic"], n_splits=3, n_repeats=1,
                              n_pca_grid=[3], n_null=2)  # fmt: skip
    stats = dataclasses.replace(cfg.stats, n_permutations=99, n_bootstrap=20, n_bootstrap_models=8, classification=clf)
    return dataclasses.replace(cfg, stats=stats)


@pytest.fixture
def project(cfg: Config):
    cfg = _small(cfg)
    d = make_cohort("shape", n_per_cpc=24, n_pts=70, seed=3, strength=1.4)
    paths = Paths.from_config(cfg)
    paths.cohort_dir.mkdir(parents=True, exist_ok=True)
    ids = list(d.patient_ids)
    subset = ["discovery" if i % 2 == 0 else "confirmation" for i in range(len(ids))]
    pd.DataFrame({"patient_id": ids, "subset": subset}).to_parquet(paths.split_table)
    pd.DataFrame({"patient_id": ids, "cpc": d.cpc.astype(float)}).to_parquet(paths.outcomes_table)
    sex = np.where(d.covariates["sex_M"].to_numpy() == 1, "M", "F")
    pd.DataFrame({"patient_id": ids, "sex": sex}).to_parquet(paths.patients_table)
    pd.DataFrame({"patient_id": ids, "edf_sequence": 0, "file_order": 0, "layout_id": d.layout, "analysed": True}).to_parquet(paths.recordings_table)
    paths.processed.mkdir(parents=True, exist_ok=True)
    d.benchmarks.rename_axis("patient_id").reset_index().to_parquet(paths.benchmarks_table)
    for i, pid in enumerate(ids):
        paths.ensure(paths.topology(pid))
        np.savez(paths.topology(pid), **{k: v[i] for k, v in d.curves.items()})
    for name in cfg.decisions.names:
        cfg.decisions.lock(name, LOCKS.get(name, 1), "test")
    return cfg, d, paths


def test_load_stats_data_contract_and_counts(project):
    cfg, d, paths = project
    data = load_stats_data(cfg, "discovery")
    assert data.n == 60 and data.meta["n_without_topology"] == 0
    assert data.has_variant("landscape", "norm") and not data.has_variant("landscape", "norm", "cont")
    assert data.curves[curve_key("landscape", 1)].shape == (60, 3, 80)
    assert list(data.covariates.columns) == ["sex_M"] and data.benchmarks.shape[0] == 60
    assert data.layout is not None and set(data.layout) <= {"A", "B", "C"}
    paths.topology(str(data.patient_ids[0])).unlink()  # a missing topology file is counted, not hidden
    assert load_stats_data(cfg, "discovery").meta["n_without_topology"] == 1


def test_loading_refuses_inside_outcome_blind_stage(project):
    cfg, *_ = project
    with outcome_blind(), pytest.raises(OutcomeAccessError):
        load_stats_data(cfg, "discovery")


def test_strata_pool_small_groups():
    import pandas as pd

    df = pd.DataFrame({"sex": ["M"] * 30 + ["F"] * 30 + ["F"], "layout": ["A"] * 30 + ["B"] * 30 + ["Z"]})
    strata = make_strata(df, 10)
    assert strata[-1] == "pooled" and len(set(strata)) == 3


def test_settings_from_locked_decisions(project):
    cfg, *_ = project
    st = settings_from_config(cfg)
    assert st.outcome_scheme == "ordinal_1_5" and st.ordinal and st.n_components == 4
    assert st.weights == {"h0": 1.0, "h1": 1.0}


def test_discovery_then_one_shot_confirmation(project):
    cfg, d, paths = project
    run_discovery(cfg)
    disc = json.loads((paths.stats_dir / "discovery" / "results.json").read_text())
    assert disc["n_patients"] == 60 and disc["primary"]["joint"]["p_trend"] < 0.1
    assert (paths.stats_dir / "discovery" / "frozen_norm.npz").exists()
    assert disc["figures"] and all(__import__("pathlib").Path(f).exists() for f in disc["figures"])
    assert disc["secondary_temporal"]["available"] is False  # Stage 8 outputs do not exist yet
    assert disc["sensitivities"]["cpc_1_2_vs_4_5"]["available"]
    assert not paths.confirmation_lock.exists()

    run_confirmation(cfg)
    conf = json.loads((paths.stats_dir / "confirmation" / "results.json").read_text())
    assert conf["n_patients"] == 60 and "classification" in conf
    assert json.loads(paths.confirmation_lock.read_text())["status"] == "completed"
    with pytest.raises(ConfirmationAlreadyRun):
        run_confirmation(cfg)


def test_confirmation_without_discovery_fails_before_any_refit(project):
    cfg, _, paths = project
    with pytest.raises(FileNotFoundError, match="discovery"):
        run_confirmation(cfg)
    assert not (paths.stats_dir / "confirmation" / "results.json").exists()
    assert not paths.confirmation_lock.exists()  # the one-shot lock was NOT spent by the failed attempt
