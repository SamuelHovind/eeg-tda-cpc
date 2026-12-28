"""Stage 0 on a synthetic dataset shaped like the real one (no patient data involved)."""

import dataclasses
import math
from pathlib import Path

import pandas as pd
import pytest

from eegtda.cohort import metadata
from eegtda.cohort.metadata import MetadataError, parse_cpc
from eegtda.config import Config
from eegtda.schemas import OUTCOME_COLUMNS, PATIENT_COLUMNS, RECORDING_COLUMNS
from eegtda.utils.outcome_guard import OutcomeAccessError, outcome_blind

from .conftest import CPCS


def test_parse_cpc():
    s = pd.Series(["1", "2.0", "CPC 3", " cpc4 ", "5", "", None, "0", "6", "1.5", "10", "good"])
    out = parse_cpc(s).tolist()
    assert out[:5] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert all(math.isnan(x) for x in out[5:])


def test_ingestion_tables(dcfg: Config):
    summary = metadata.build_patient_tables(dcfg)
    assert summary["n_patients"] == 40
    assert summary["n_recordings"] == sum(1 + i % 3 for i in range(40))
    assert summary["n_cpc_missing"] == 2
    assert summary["n_recordings_eeg_incomplete"] == 0
    assert summary["n_layouts"] == 2

    rec = metadata.index_recordings(dcfg)
    assert list(rec.columns) == list(RECORDING_COLUMNS)
    a, b = rec[rec["eeg_fs_hz"] == 256.0], rec[rec["eeg_fs_hz"] == 200.0]
    assert set(a["eeg_unit"]) == {"uV"} and set(a["eeg_unit_scale_to_uv"]) == {1.0}
    assert set(b["eeg_unit"]) == {"mV"} and set(b["eeg_unit_scale_to_uv"]) == {1000.0}
    assert (rec["json_duration_s"] == (rec["edf_duration_s"])).all()
    assert rec["edf_path"].map(lambda p: p.endswith(".edf")).all()  # incl. the name-resolved one

    patients = metadata.load_patients(dcfg)
    assert list(patients.columns) == list(PATIENT_COLUMNS)
    assert "cpc" not in patients.columns  # outcome-linked data is not in the covariate table
    assert len(patients) == 40


def test_outcomes_are_guarded(dcfg: Config):
    metadata.build_patient_tables(dcfg)
    out = metadata.load_outcomes(dcfg)
    assert list(out.columns) == list(OUTCOME_COLUMNS)
    assert out["cpc"].notna().sum() == 38
    assert sorted(out["cpc"].dropna().astype(int).tolist()) == sorted(c for c in CPCS if c)
    with outcome_blind():
        with pytest.raises(OutcomeAccessError):
            metadata.load_outcomes(dcfg)
        with pytest.raises(OutcomeAccessError):
            metadata.read_metadata(dcfg)
        assert len(metadata.index_recordings(dcfg)) > 0  # recordings table is outcome-blind
        assert len(metadata.load_patients(dcfg)) == 40


def _strict(cfg: Config) -> Config:
    return dataclasses.replace(cfg, cohort=dataclasses.replace(cfg.cohort, max_problem_share=0.0))


def test_conflicting_cpc_across_recordings_is_rejected(dcfg: Config):
    csv = dcfg.dataset.metadata_csv
    df = pd.read_csv(csv, dtype=str)
    two = df.index[df["patient_key"] == "P002"]  # patient with 3 recordings
    df.loc[two[0], "cpc_discharge"], df.loc[two[1], "cpc_discharge"] = "1", "5"
    df.to_csv(csv, index=False)
    out = metadata.read_metadata(dcfg)  # 1 of 40 patients: tolerated, CPC set to missing
    assert out.loc[out["patient_key"] == "P002", "cpc"].isna().all()
    with pytest.raises(MetadataError, match="conflicting cpc"):
        metadata.read_metadata(_strict(dcfg))


def test_missing_header_and_missing_file(dcfg: Config):
    bad_cols = dataclasses.replace(dcfg.dataset, columns={**dcfg.dataset.columns, "cpc": "no_such_header"})
    with pytest.raises(MetadataError, match="no_such_header"):
        metadata.read_metadata(dataclasses.replace(dcfg, dataset=bad_cols))
    assert dcfg.dataset.metadata_csv is not None
    sorted((Path(dcfg.dataset.metadata_csv).parent / "json").glob("*.json"))[0].unlink()
    with pytest.raises(MetadataError, match="missing EDF/JSON"):
        metadata.build_patient_tables(_strict(dcfg))
    s = metadata.build_patient_tables(dcfg)  # one missing file: left out and counted
    assert s["n_recordings_left_out"] == 1 and s["n_patients"] == 40


def test_single_bad_rows_do_not_stop_stage0(dcfg: Config):
    csv = dcfg.dataset.metadata_csv
    df = pd.read_csv(csv, dtype=str)
    df.loc[0, "edf_sequence"] = "x"  # P000 has this one recording: ordered last, still analysed
    df.loc[1, "json_file"] = ""  # P001's first of two: left out
    df.to_csv(csv, index=False)
    bad = sorted((Path(csv).parent / "json").glob("P003*.json"))[0]  # P003's only recording
    bad.write_bytes(b"\xff\xfe not json")
    s = metadata.build_patient_tables(dcfg)
    p = metadata.load_patients(dcfg).set_index("patient_id")
    assert s["n_recordings_left_out"] == 1 and p.loc["P000", "eligible"] and p.loc["P001", "n_recordings"] == 1
    assert p.loc["P003", "n_recordings"] == 0 and not p.loc["P003", "eligible"]



