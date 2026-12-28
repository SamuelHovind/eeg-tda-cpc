"""File handling on the secure side: folders, names, encodings, odd IDs, and the data-use report."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eegtda.cohort import data_use, metadata, reporting
from eegtda.config import Config
from eegtda.export import ExportRefused, check, identifiers
from eegtda.paths import Paths, file_id
from eegtda.preprocessing.harmonize import harmonize_patient
from tests.conftest import EEG_MODERN, _channels
from tests.edf_writer import write_edf


def test_paths_are_resolved_and_never_guessed(tmp_path: Path):
    for f in ("a/p1/x.edf", "a/p2/x.edf", "b/only.EDF", "c/w.edf"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_bytes(b"")
    r = metadata._PathResolver(tmp_path)
    assert r("a/p1/x.edf") == tmp_path / "a/p1/x.edf"
    assert r("c\\w.edf") == tmp_path / "c/w.edf"  # Windows separators
    assert r("D:/old/place/only.edf") == tmp_path / "b/only.EDF"  # moved, other letter case
    assert r("elsewhere/p2/x.edf") == tmp_path / "a/p2/x.edf"  # the shared folder decides
    assert r("x.edf") is None and r.ambiguous == 1  # two candidates: not found, never guessed
    assert r("missing.edf") is None and r.ambiguous == 1


def test_odd_ids_make_safe_and_different_file_names():
    assert file_id("a1b2.c-3_X") == "a1b2.c-3_X"
    odd = ["r/1", "r:1", "r 1", "r\\1", "../r1", "r1.", "x" * 300]
    names = [file_id(k) for k in odd]
    assert len(set(names)) == len(odd) and all(len(n) < 100 and "/" not in n and ":" not in n for n in names)


@pytest.mark.parametrize("enc,sep", [("utf-8", ","), ("utf-8-sig", ","), ("latin-1", ";")])
def test_metadata_encodings_and_separators(tmp_path: Path, enc, sep):
    f = tmp_path / "m.csv"
    f.write_bytes(f"a{sep} b \nø{sep}2\n".encode(enc))
    df = metadata._read_csv(f)
    assert list(df.columns) == ["a", "b"] and df.loc[0, "a"] == "ø"


def test_short_numeric_ids_do_not_block_the_export(cfg: Config):
    p = Paths.from_config(cfg)
    p.cohort_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"patient_id": ["350", "1234567", "PAT7"]}).to_parquet(p.patients_table)
    ids = identifiers(cfg)
    check({"text": "n = 350"}, ids, "x")
    for bad in ("1234567", "PAT7"):
        with pytest.raises(ExportRefused):
            check([f"see {bad}"], ids, "x")


@pytest.fixture
def study_files(cfg: Config, tmp_path: Path) -> Config:
    root, rows, rng = tmp_path / "ds", [], np.random.default_rng(0)
    (root / "sub").mkdir(parents=True)

    def add(pid, rec, day, labels=EEG_MODERN, broken=False, write=True):
        rows.append({"edf_file": f"sub/{rec}.edf", "json_file": f"sub/{rec}.json", "recording_key": rec,
                     "patient_key": pid, "edf_sequence": 1, "sex": "male", "cpc_discharge": 1,
                     "days_from_arrest": day, "recording_duration_seconds": 10, "extra": 1})  # fmt: skip
        if write:
            sig = [(c, 256.0, rng.normal(size=2560) * 20) for c in (*labels, "EKG", "Ward 7")]
            f = write_edf(root / "sub" / f"{rec}.edf", sig)
            if broken:
                f.write_bytes(f.read_bytes()[:500])
            js = {"channels": _channels([*labels, "EKG", "Ward 7"], 256.0, "uV", 10.0)}
            (root / "sub" / f"{rec}.json").write_text(json.dumps(js))

    for i in range(20):
        add(f"P{i:02d}", f"r{i}", 1 + i % 2)
    add("P20", "early", 0)
    add("P21", "late", 5)
    for i in range(22, 28):
        add(f"P{i}", f"few{i}", 1, labels=EEG_MODERN[:8])
    add("P00", "bad", 1, broken=True)  # P00's other file must still be used
    add("P28", "gone", 1, write=False)
    csv = root / "metadata.csv"
    pd.DataFrame(rows + rows[:1]).to_csv(csv, index=False)
    return dataclasses.replace(cfg, dataset=dataclasses.replace(cfg.dataset, metadata_csv=str(csv)))


def test_every_file_and_patient_is_accounted_for(study_files: Config):
    c = study_files
    metadata.build_patient_tables(c)
    s = data_use.selection(c)
    assert s["files"]["total"] == "31" and s["files"]["SELECTED"] == "21"
    assert s["files"]["day 1-2, but not all 19 electrodes"] == "*"  # 31 - 21 - 6 would show that each "<5" is 1
    assert all(s["files"][k] == "<5" for k in ("recorded before day 1", "recorded after day 2", "row listed twice",
                                               "EDF or JSON file not found"))  # fmt: skip
    assert s["patients"]["SELECTED"] == "20" and s["patients"]["total"] == "29"
    assert s["channels not used (number of files)"] == {"ekg": "29", "other channels": "29"}  # no free text
    assert "Ward" not in json.dumps(s) and s["metadata columns"]["not used"] == "<5"

    assert len(harmonize_patient(c, "P00")) == 1  # one unreadable EDF does not stop the patient
    skip = json.loads(Paths.from_config(c).harmonized_skip("bad").read_text())
    assert skip["reason"] == "unreadable_edf"


def test_parts_must_add_up():
    assert data_use._block(12, {"a": 10, "b": 2}) == {"total": "12", "a": "*", "b": "<5"}
    with pytest.raises(AssertionError):
        data_use._block(12, {"a": 10})
    assert reporting.MIN_CELL == 5
