"""pilot/export.py: small counts masked, identifiers refused, only the listed files leave."""

import dataclasses
import json

import pandas as pd
import pytest
import yaml

from eegtda.paths import Paths
from eegtda.pilot import export as ex


def test_mask_counts_and_small_denominators():
    m = ex.mask({"n_patients": 3, "zero": 0, "big": 12, "flag": True,
                 "rate": {"rate": 0.33, "ci_low": 0.1, "n": 3, "label": "x"},
                 "ok": {"rate": 0.2, "n": 50}, "list": [1, 7],
                 "why": "only 4 windows below 2.5 uV; 3 patients; 40 windows; 2.5 uV"})  # fmt: skip
    assert m["n_patients"] == "<5" and m["zero"] == 0 and m["big"] == 12 and m["flag"] is True
    assert m["rate"] == {"rate": None, "ci_low": None, "n": "<5", "label": "x"}
    assert m["ok"] == {"rate": 0.2, "n": 50} and m["list"] == ["<5", 7]
    assert m["why"] == "only <5 windows below 2.5 uV; <5 patients; 40 windows; 2.5 uV"


@pytest.mark.parametrize(
    "bad, what",
    [("NPZ000123", "ID"), ("rec_0042.edf", "file name"), ("2026-11-28", "date"), ("28.11.26", "date"),
     ("10.15.00", "clock time")],
)  # fmt: skip
def test_check_refuses_identifiers(bad, what):
    with pytest.raises(ex.ExportRefused, match=what.split()[0] if what != "ID" else "ID"):
        ex.check({"a": {"rationale": f"see {bad}"}}, {"NPZ000123"}, "x.json")
    ex.check({"a": "2.5 uV, 0.075, 7.5 %"}, {"NPZ000123"}, "x.json")  # ordinary numbers pass


def _pilot(cfg_pilot, tmp_path, extra: str = ""):
    c = dataclasses.replace(cfg_pilot, root=tmp_path)
    paths = Paths.from_config(c)
    paths.pilot_dir.mkdir(parents=True)
    (paths.pilot_dir / "pilot_report.json").write_text(json.dumps({"n_patients": 4, "note": extra}))
    (paths.pilot_dir / "proposed_locks.yaml").write_text(
        yaml.safe_dump({"verdict": "RED", "reason": "only 3 windows"})
    )
    (paths.pilot_dir / "other.json").write_text("{}")  # not on the list: never exported
    paths.cohort_dir.mkdir(parents=True)
    pd.DataFrame({"patient_id": ["PATIENT01"], "recording_id": ["REC0001"]}).to_parquet(
        paths.recordings_table
    )
    return c, paths


def test_export_writes_masked_files_and_manifest(cfg_pilot, tmp_path):
    c, paths = _pilot(cfg_pilot, tmp_path)
    out = ex.export(c)
    assert sorted(f.name for f in out.iterdir()) == [
        "MANIFEST.txt",
        "pilot_report.json",
        "proposed_locks.yaml",
    ]
    assert json.loads((out / "pilot_report.json").read_text())["n_patients"] == "<5"
    assert yaml.safe_load((out / "proposed_locks.yaml").read_text())["reason"] == "only <5 windows"
    assert len((out / "MANIFEST.txt").read_text().splitlines()) == 2


def test_export_refuses_a_report_with_an_id(cfg_pilot, tmp_path):
    c, paths = _pilot(cfg_pilot, tmp_path, extra="checked REC0001 by hand")
    with pytest.raises(ex.ExportRefused, match="ID"):
        ex.export(c)
    assert not (paths.results / "export" / "pilot").exists()  # nothing written
