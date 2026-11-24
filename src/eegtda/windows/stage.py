"""Stage 2 entry point (per patient): window table with QC flags and background class.

For every harmonized recording of the patient, in file_order: cut windows (optionally overlapping,
decision `window_overlap`), re-reference each window with the locked scheme, raise artifact flags
(Stage 1 QC series supply the flat-channel and mains measures) and classify the background.
Windows never span two files. Output: Paths.windows(patient_id), schemas.WINDOW_COLUMNS.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eegtda.cohort.metadata import index_recordings
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.preprocessing.harmonize import apply_reference, load_harmonized, load_qc
from eegtda.schemas import WINDOW_COLUMNS
from eegtda.utils.logging import get_logger
from eegtda.windows.artifacts import detect_artifacts
from eegtda.windows.background import background_features
from eegtda.windows.windowing import make_window_table, window_geometry

log = get_logger("windows.stage")


def _qc_for_window(qc: dict[str, np.ndarray], start_s: float, stop_s: float) -> tuple[float, float]:
    """(largest flat-channel share, mean mains share) over the 5 s bins a window touches."""
    bin_s = float(qc["bin_s"])
    b0, b1 = int(start_s // bin_s), int(np.ceil(stop_s / bin_s))
    flat, mains = qc["flat_fraction"][b0:b1], qc["mains_ratio"][b0:b1]
    flat_max = float(np.nanmax(flat)) if flat.size else 0.0
    mains_mean = float(np.nanmean(mains)) if mains.size and np.isfinite(mains).any() else float("nan")
    return flat_max, mains_mean


def windows_for_recording(cfg: Config, patient_id: str, row) -> pd.DataFrame:  # noqa: ANN001
    scheme = str(cfg.decisions.get("reference"))
    data, meta = load_harmonized(cfg, str(row.recording_id))
    qc = load_qc(cfg, str(row.recording_id))
    sfreq = float(meta["sfreq_hz"])
    length, _ = window_geometry(cfg, sfreq)
    table = make_window_table(
        cfg, str(row.recording_id), data.shape[1], sfreq,
        days_from_arrest=float(row.days_from_arrest), start_time_of_day_s=meta.get("start_time_of_day_s"),
    )  # fmt: skip
    flags, valid, bg, frac, bursts = [], [], [], [], []
    for w in table.itertuples(index=False):
        x = apply_reference(np.asarray(data[:, w.start_sample : w.start_sample + length], dtype=np.float64), scheme)
        flat_max, mains = _qc_for_window(qc, w.start_s, w.stop_s)
        f = detect_artifacts(x, sfreq, cfg.windows.artifact, flat_fraction=flat_max, mains_ratio=mains)
        feat = background_features(x, sfreq, cfg.windows.background)
        flags.append(";".join(f))
        valid.append(not f)
        bg.append(feat["background_class"])
        frac.append(feat["suppression_fraction"])
        bursts.append(feat["n_bursts"])
    table["patient_id"] = patient_id
    table["file_order"] = int(row.file_order)
    table["artifact_flags"] = flags
    table["is_valid"] = np.array(valid, dtype=bool)
    table["background_class"] = bg
    table["suppression_fraction"] = frac
    table["n_bursts"] = bursts
    table["sedation_status"] = "unknown"
    return table


def run(cfg: Config, patient_id: str | None = None) -> None:
    assert patient_id is not None, "per-patient stage"
    paths = Paths.from_config(cfg)
    rec = index_recordings(cfg)
    rec = rec[rec["patient_id"] == patient_id].sort_values("file_order")
    tables, missing = [], 0
    for row in rec.itertuples(index=False):
        if not paths.harmonized(str(row.recording_id)).exists():
            missing += 1  # not harmonized in Stage 1 (e.g. incomplete layout)
            continue
        tables.append(windows_for_recording(cfg, patient_id, row))
    out = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame({c: [] for c in WINDOW_COLUMNS})
    out["window_id"] = np.arange(len(out), dtype=np.int64)
    out = out[list(WINDOW_COLUMNS)]
    paths.windows(patient_id).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(paths.windows(patient_id), index=False)
    log.info(
        "Stage 2: %d window(s) from %d recording(s) (%d without harmonized data); %d valid",
        len(out), len(tables), missing, int(out["is_valid"].sum()) if len(out) else 0,
    )  # fmt: skip
