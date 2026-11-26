"""scripts/npz_to_viking_layout.py: npz test recordings -> EDF + JSON + metadata.csv (dev data only)."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eegtda.cohort import metadata
from eegtda.config import Config
from eegtda.preprocessing.channels import map_channel_names, missing_channels
from eegtda.preprocessing.edf import EdfFile

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "npz_conv", REPO / "scripts" / "npz_to_viking_layout.py"
)
assert _spec is not None and _spec.loader is not None
conv = importlib.util.module_from_spec(_spec)
sys.modules["npz_conv"] = conv  # dataclasses look the module up
_spec.loader.exec_module(conv)

REF = ["Fp1", "Fp2", "F7", "F8", "F3", "F4", "T3", "T4", "C3", "C4", "T5", "T6", "P3", "P4",
       "O1", "O2", "Fz", "Cz", "Pz", "Oz"]  # fmt: skip
BIPOLAR = ["Fp1-F7", "F7-T3", "T3-T5", "T5-O1", "Fp2-F8", "F8-T4", "T4-T6", "T6-O2", "Fp1-F3",
           "F3-C3", "C3-P3", "P3-O1", "Fp2-F4", "F4-C4", "C4-P4", "P4-O2", "Fz-Cz", "Cz-Pz"]  # fmt: skip
FS = 250


def _make_source(root: Path, seconds: list[float]) -> Path:
    """A miniature of the npz set: 38 channels in volts, metadata.csv with Windows paths."""
    root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for i, sec in enumerate(seconds):
        pid = f"patient_{i:06d}"
        n = int(sec * FS)
        ref = rng.normal(0, 8e-6, size=(20, n)).astype(np.float32)  # ~8 uV, like the real set
        name = {c: k for k, c in enumerate(REF)}
        bip = np.stack([ref[name[a]] - ref[name[b]] for a, b in (p.split("-") for p in BIPOLAR)])
        np.savez_compressed(
            root / f"{pid}.npz",
            eeg=np.vstack([ref, bip]),
            sr=np.int32(FS),
            channels=np.array(REF + BIPOLAR, dtype="<U6"),
            labels_sec=np.zeros(int(sec), dtype=np.uint8),
        )
        rows.append({"patient_id": pid, "file": f"D:\\elsewhere\\train\\{pid}.npz", "age": 40 + i,
                     "sex": "MF"[i % 2], "duration_s": sec, "n_samples": n, "n_seizures": i % 3,
                     "n_channels": 38})  # fmt: skip
    pd.DataFrame(rows).to_csv(root / "metadata.csv", index=False)
    return root


def test_conversion_round_trip_and_stage0(tmp_path: Path, cfg: Config):
    src = _make_source(tmp_path / "train", [125.4, 90.0, 61.0, 200.0])
    out = tmp_path / "viking"
    meta = conv.convert(
        [src], out, max_minutes=3.0, files_per_patient=2, modern_fraction=0.5, seed=1
    )

    assert len(meta) == 8 and set(meta["edf_sequence"]) == {0, 1}
    assert list(meta.columns[: len(conv.METADATA_COLUMNS)]) == list(conv.METADATA_COLUMNS)
    assert "adf_duration_seconds" not in meta.columns  # as in the real file
    assert meta.groupby("patient_key")["days_from_arrest"].nunique().eq(1).all()

    # signal: microvolts, scalp + Oz only, truncated to whole seconds and to max_minutes
    with np.load(src / "patient_000000.npz") as z:
        x_src = z["eeg"][:20].astype(np.float64) * 1e6
    parts = [EdfFile(out / f"edf/NPZ000000_{j}.edf") for j in range(2)]
    assert sum(e.duration_s for e in parts) == 125.0
    for e in parts:
        assert e.labels[-1] == "Oz" and len(e.labels) == 20
        assert e.sampling_rate(e.labels[0]) == FS
        mapping = map_channel_names(e.labels, cfg.dataset.channel_aliases)
        assert missing_channels(mapping) == [] and "Oz" not in mapping
    joined = np.concatenate([parts[0].read("Fp1"), parts[1].read("Fp1")])
    assert np.max(np.abs(joined - x_src[0, : joined.size])) < 0.01  # 16-bit step is ~0.003 uV here
    assert (
        EdfFile(out / "edf/NPZ000003_1.edf").duration_s
        + EdfFile(out / "edf/NPZ000003_0.edf").duration_s
        == 180
    )

    # sidecar agrees with the EDF header
    side = json.loads((out / "json/NPZ000000_0.json").read_text())["channels"]
    assert [c["label"] for c in side] == parts[0].labels
    assert side[0]["sample_count"] == parts[0].n_samples(parts[0].labels[0])

    # Stage 0 ingests it with the default column mapping
    dcfg = dataclasses.replace(
        cfg, dataset=dataclasses.replace(cfg.dataset, metadata_csv=str(out / "metadata.csv"))
    )
    df = metadata.read_metadata(dcfg)
    assert len(df) == 8 and df["cpc"].isin([1, 2, 3, 4, 5]).sum() + df["cpc"].isna().sum() == 8
    summary = metadata.build_patient_tables(dcfg)
    assert summary["n_recordings_eeg_incomplete"] == 0 and summary["n_patients"] == 4


def test_modern_names_and_rerun_skips(tmp_path: Path):
    src = _make_source(tmp_path / "train", [30.0, 30.0, 30.0, 30.0, 30.0, 30.0])
    out = tmp_path / "viking"
    meta = conv.convert([src], out, modern_fraction=1.0)
    assert EdfFile(out / "edf/NPZ000000_0.edf").labels[7] == "T7"
    assert meta["dev_modern_names"].all()
    mtime = (out / "edf/NPZ000000_0.edf").stat().st_mtime_ns
    again = conv.convert([src], out, modern_fraction=1.0)
    assert (out / "edf/NPZ000000_0.edf").stat().st_mtime_ns == mtime
    pd.testing.assert_frame_equal(meta, again)


def test_synthetic_fields_are_seeded_and_signal_independent():
    ids = [f"patient_{i:06d}" for i in range(400)]
    a = conv.synthetic_fields(ids, 7, 0.3)
    pd.testing.assert_frame_equal(a, conv.synthetic_fields(ids, 7, 0.3))
    assert not a.equals(conv.synthetic_fields(ids, 8, 0.3))
    assert set(a["day"]) <= {0, 1, 2, 3} and a["day"].isin([1, 2]).mean() > 0.8
    cpc = pd.to_numeric(a["cpc"], errors="coerce")
    assert cpc.isna().any() and set(cpc.dropna()) == {1, 2, 3, 4, 5}


def test_out_inside_repo_is_refused(tmp_path: Path):
    src = _make_source(tmp_path / "train", [10.0])
    with pytest.raises(SystemExit):
        conv.main([str(src), "--out", str(REPO / "data" / "raw" / "x")])


def test_local_config_is_written_without_yaml_and_loads(tmp_path: Path, tmp_configs: Path):
    target = tmp_configs / "local_npz.yaml"
    conv.write_local_config(
        tmp_configs / "default.yaml", target, tmp_path / "viking" / "metadata.csv"
    )
    cfg = Config.load(target)
    assert cfg.dataset.metadata_csv == (tmp_path / "viking" / "metadata.csv").resolve().as_posix()
    assert cfg.paths.interim_dir == "data/interim/npz_test"
    assert cfg.paths.processed_dir == "data/processed/npz_test"
    assert cfg.paths.results_dir == "results/npz_test"
    assert cfg.paths.raw_dir == "data/raw"
    with pytest.raises(conv.ConversionError):
        conv.write_local_config(
            tmp_configs / "default.yaml", tmp_path / "elsewhere.yaml", tmp_path / "m.csv"
        )
