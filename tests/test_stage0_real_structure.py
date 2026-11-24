"""Stage 0 against the quirks found in the real metadata (structure profile, no patient data):
no EDF-duration column, repeated (patient, edf_sequence) pairs, repeated recording_key values,
and sidecars that sometimes list the EDF+ annotation channel."""

import dataclasses
import json
from pathlib import Path

import pandas as pd

from eegtda.cohort import metadata
from eegtda.config import Config
from tests.conftest import EEG_MODERN, _channels


def _write(root: Path, rows: list[dict], with_annotation: set[str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for r in rows:
        labels = EEG_MODERN + ["EKG"]
        if r["json_file"] in with_annotation:
            labels = labels + ["EDF Annotations"]
        (root / r["json_file"]).write_text(json.dumps({"channels": _channels(labels, 500.0, "uV", 120.0)}))
        (root / r["edf_file"]).write_bytes(b"")
    csv = root / "metadata.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)  # NOTE: no adf_duration_seconds column
    return csv


def _row(rec, pat, seq, day, edf=None):
    return {
        "edf_file": edf or f"{rec}.edf",
        "json_file": f"{rec}.json",
        "recording_key": rec,
        "patient_key": pat,
        "edf_sequence": seq,
        "sex": "male",
        "cpc_discharge": 3,
        "days_from_arrest": day,
        "recording_duration_seconds": 120,
    }


def _cfg(cfg: Config, csv: Path) -> Config:
    return dataclasses.replace(cfg, dataset=dataclasses.replace(cfg.dataset, metadata_csv=str(csv)))


def test_real_structure_is_ingested(cfg: Config, tmp_path: Path):
    rows = [
        _row("A1", "P1", 1, 3),
        _row("A2", "P1", 1, 3),  # same day, same sequence: order is ambiguous
        _row("A3", "P1", 1, 1),  # earlier day, same sequence number: must come first
        _row("B1", "P2", 1, 2),
        _row("B2", "P2", 2, 5),
    ]
    csv = _write(tmp_path / "ds", rows, with_annotation={"A2.json"})
    dcfg = _cfg(cfg, csv)

    summary = metadata.build_patient_tables(dcfg)  # must not raise
    assert summary["n_recordings"] == 5 and summary["n_patients"] == 2
    assert summary["n_repeated_edf_sequence"] == 2
    assert summary["n_order_ambiguous"] == 2

    rec = metadata.index_recordings(dcfg).set_index("recording_id")
    assert rec.loc["A3", "file_order"] == 0
    assert {rec.loc["A1", "file_order"], rec.loc["A2", "file_order"]} == {1, 2}
    assert bool(rec.loc["A1", "order_ambiguous"]) and bool(rec.loc["A2", "order_ambiguous"])
    assert not bool(rec.loc["A3", "order_ambiguous"]) and not bool(rec.loc["B1", "order_ambiguous"])
    # duration comes from the sidecar when metadata.csv has no EDF-duration column
    assert (rec["edf_duration_s"] == 120.0).all()
    # the annotation channel in one sidecar does not create a new layout
    assert rec["layout_id"].nunique() == 1 and (rec["n_channels"] == len(EEG_MODERN) + 1).all()


def test_repeated_recording_keys_get_unique_ids(cfg: Config, tmp_path: Path):
    rows = [
        dict(_row("K", "P1", 1, 1, edf="a.edf"), json_file="a.json"),  # same key, different files
        dict(_row("K", "P1", 2, 1, edf="b.edf"), json_file="b.json"),
        dict(_row("K", "P2", 1, 1, edf="c.edf"), json_file="c.json"),
        _row("U", "P2", 2, 2),
    ]
    csv = _write(tmp_path / "ds", rows, with_annotation=set())
    dcfg = _cfg(cfg, csv)

    summary = metadata.build_patient_tables(dcfg)
    assert summary["n_rows_with_repeated_recording_key"] == 3
    ids = metadata.index_recordings(dcfg)["recording_id"]
    assert ids.is_unique and len(ids) == 4
    assert "U" in set(ids) and all(i.startswith("K.") for i in ids if i != "U")


def test_exact_duplicate_rows_are_dropped_once(cfg: Config, tmp_path: Path):
    rows = [_row("A", "P1", 1, 1), _row("A", "P1", 1, 1), _row("B", "P2", 1, 1)]
    csv = _write(tmp_path / "ds", rows, with_annotation=set())
    summary = metadata.build_patient_tables(_cfg(cfg, csv))
    assert summary["n_exact_duplicate_rows_dropped"] == 1 and summary["n_recordings"] == 2
