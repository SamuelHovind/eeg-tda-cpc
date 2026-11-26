"""Stage 0 analysis set: days 1-2, duplicate copies from EDF headers, eligibility, flow table."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eegtda.cohort import metadata, reporting, split
from eegtda.cohort import stage as stage0
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.preprocessing.harmonize import harmonize_patient

from .edf_writer import write_edf

EEG = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz",
       "P4", "T6", "O1", "O2"]  # fmt: skip


def _rec(**kw):
    base = dict(recording_id="R", patient_id="P", file_order=0, days_from_arrest=1, layout_id="L",
                eeg_complete=True, json_duration_s=600.0, edf_duration_s=600.0, header_start_s=36000.0)  # fmt: skip
    return {**base, **kw}


def test_mark_analysis_set_rules():
    rows = [
        _rec(recording_id="A0", patient_id="A", file_order=0, days_from_arrest=0),  # day 0: out
        _rec(recording_id="A1", patient_id="A", file_order=1),  # analysed
        _rec(
            recording_id="A2", patient_id="A", file_order=2
        ),  # same day/layout/length/start: copy of A1
        _rec(
            recording_id="A3", patient_id="A", file_order=3, header_start_s=36600.0
        ),  # starts at A1's end
        _rec(recording_id="A4", patient_id="A", file_order=4, days_from_arrest=3),  # day 3: out
        _rec(recording_id="B0", patient_id="B", eeg_complete=False),  # 8 channels: out
        _rec(recording_id="C0", patient_id="C", header_start_s=math.nan),
        _rec(
            recording_id="C1", patient_id="C", file_order=1, header_start_s=math.nan
        ),  # no start time
        _rec(recording_id="D0", patient_id="D", days_from_arrest=2, json_duration_s=300.0),
        _rec(recording_id="D1", patient_id="D", file_order=1, days_from_arrest=2, layout_id="M"),
    ]
    out, counts = metadata.mark_analysis_set(pd.DataFrame(rows), [1, 2])
    r = out.set_index("recording_id")
    assert r["analysed"].to_dict() == {
        "A0": False, "A1": True, "A2": False, "A3": True, "A4": False, "B0": False,
        "C0": True, "C1": True, "D0": True, "D1": True,
    }  # fmt: skip
    assert r.loc["A2", "duplicate_of"] == "A1" and (r.drop(index="A2")["duplicate_of"] == "").all()
    assert (
        r.loc[["C0", "C1"], "possible_duplicate"].all()
        and not r.loc[["A1", "D0", "D1"], "possible_duplicate"].any()
    )
    assert r.loc["A3", "gap_from_previous_s"] == 0.0  # contiguous with A1 (A2 is a copy, skipped)
    assert np.isnan(r.loc["A1", "gap_from_previous_s"])
    assert counts == {
        "n_recordings_outside_analysis_days": 2,
        "n_recordings_incomplete_on_analysis_days": 1,
        "n_duplicate_copies_dropped": 1,
        "n_possible_duplicates_kept": 2,
        "n_recordings_without_header_time": 2,
        "n_recordings_analysed": 6,
    }


def test_mask_row_hides_small_cells_and_their_complement():
    assert reporting.mask_row({"a": 12, "b": 3, "c": 0, "d": 7}) == {
        "a": "12",
        "b": "<5",
        "c": "0",
        "d": "*",
    }
    assert reporting.mask_row({"a": 12, "b": 3, "c": 2}) == {"a": "12", "b": "<5", "c": "<5"}
    assert reporting.mask_row({"a": 5, "b": 0}) == {"a": "5", "b": "0"}


def _dataset(root: Path) -> Path:
    """Real (tiny) EDFs so the header start time is read. Patients:
    E1..E6 day 1 or 2 (eligible); X day 0 only (ineligible); Y 8 channels only (ineligible);
    E1 has an exact copy of its file; E2 has a second, distinct file on day 3."""
    root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    cpc = {"E1": 1, "E2": 2, "E3": 3, "E4": 4, "E5": 5, "E6": 5, "X": 1, "Y": 4}

    def add(rec: str, pid: str, day: int, labels: list[str], seconds: int = 20) -> None:
        sig = [(lab, 128.0, 20 * rng.normal(size=128 * seconds)) for lab in labels]
        p = write_edf(root / f"{rec}.edf", sig)
        (root / f"{rec}.json").write_text(json.dumps({"channels": [
            {"label": lab, "physical_dimension": "uV", "sample_count": 128 * seconds,
             "sampling_rate_hz": 128.0} for lab in labels]}))  # fmt: skip
        rows.append({"edf_file": p.name, "json_file": f"{rec}.json", "recording_key": rec, "patient_key": pid,
                     "edf_sequence": len([r for r in rows if r["patient_key"] == pid]), "sex": "F",
                     "cpc_discharge": cpc[pid], "days_from_arrest": day, "recording_duration_seconds": seconds})  # fmt: skip

    for k, pid in enumerate(["E1", "E2", "E3", "E4", "E5", "E6"]):
        add(f"{pid}-a", pid, 1 + k % 2, EEG)
    add("E1-copy", "E1", 1, EEG)  # same day, layout, length and header start: a copy
    add("E2-late", "E2", 3, EEG)
    add("X-a", "X", 0, EEG)
    add("Y-a", "Y", 1, EEG[:8])
    pd.DataFrame(rows).to_csv(root / "metadata.csv", index=False)
    return root / "metadata.csv"


@pytest.fixture
def acfg(cfg: Config, tmp_path: Path) -> Config:
    csv = _dataset(tmp_path / "ds")
    return dataclasses.replace(
        cfg,
        dataset=dataclasses.replace(cfg.dataset, metadata_csv=str(csv)),
        cohort=dataclasses.replace(
            cfg.cohort, pilot=dataclasses.replace(cfg.cohort.pilot, n_patients=2)
        ),
    )


def test_stage0_end_to_end_eligibility_split_flow_and_stage1(acfg: Config, caplog):
    summary = metadata.build_patient_tables(acfg)
    assert (
        summary["n_duplicate_copies_dropped"] == 1
        and summary["n_recordings_without_header_time"] == 0
    )
    assert summary["n_patients_eligible"] == 6
    rec = metadata.index_recordings(acfg).set_index("recording_id")
    assert rec.loc["E1-copy", "duplicate_of"] == "E1-a" and not rec.loc["E1-copy", "analysed"]
    assert rec.loc["E1-a", "header_start_s"] == 36000.0  # 10.00.00 in the test writer
    assert (
        not rec.loc["E2-late", "analysed"]
        and not rec.loc["X-a", "analysed"]
        and not rec.loc["Y-a", "analysed"]
    )
    pat = metadata.load_patients(acfg).set_index("patient_id")
    assert pat.loc["E1", "n_analysed_recordings"] == 1 and pat.loc["E2", "n_recordings"] == 2
    assert not pat.loc["X", "eligible"] and not pat.loc["Y", "eligible"]

    stage0.run(acfg)
    sp = pd.read_parquet(Paths.from_config(acfg).split_table).set_index("patient_id")["subset"]
    assert (
        sp[["X", "Y"]].eq("ineligible").all()
        and sp.drop(["X", "Y"]).isin(["discovery", "confirmation"]).all()
    )
    assert split.load_patient_ids(acfg, "all") == ["E1", "E2", "E3", "E4", "E5", "E6"]
    assert set(split.load_patient_ids(acfg, "pilot")) <= set(
        split.load_patient_ids(acfg, "discovery")
    )

    counts = reporting.flow_counts(acfg).set_index(["unit", "step"])
    pat_rows = counts.loc["patients"]
    assert pat_rows["total"].tolist() == [
        8,
        7,
        6,
    ]  # all -> on days 1/2 (not X) -> 19 channels (not Y)
    assert pat_rows.iloc[2][["1-2", "3", "4-5", "missing"]].tolist() == [2, 1, 3, 0]
    r = counts.loc["recordings"]["total"]
    assert r.tolist() == [
        10,
        8,
        7,
        1,
        0,
        6,
    ]  # all, on days, 19 ch, copies, possible copies, analysed
    flow = pd.read_csv(Paths.from_config(acfg).results / "cohort_flow.csv", dtype=str)
    assert set(flow.columns) == {"unit", "step", "1-2", "3", "4-5", "missing", "total"}
    assert not flow[["1-2", "3", "4-5"]].isin(["1", "2", "3", "4"]).any().any()  # masked

    written = harmonize_patient(acfg, "E1")
    assert [p.stem for p in written] == ["E1-a"] and "duplicate" in caplog.text
    harmonize_patient(acfg, "E2")
    assert "outside_analysis_days" in caplog.text


def test_split_made_before_the_day_rule_is_refused(acfg: Config):
    stage0.run(acfg)
    paths = Paths.from_config(acfg)
    old = pd.read_parquet(paths.split_table)
    old.loc[old["subset"] == "ineligible", "subset"] = (
        "discovery"  # as a pre-rule split would have it
    )
    old.to_parquet(paths.split_table, index=False)
    with pytest.raises(RuntimeError, match="Eligibility changed"):
        stage0.run(acfg)
