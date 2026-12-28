"""Stage 2 (per patient): cut every cleaned recording into minutes, check their 2 s pieces for
artifacts, and measure suppression and amplitude. A suppressed minute is kept: it is real data.

Output: Paths.windows(patient_id), columns schemas.WINDOW_COLUMNS."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from eegtda.cohort.metadata import index_recordings
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.preprocessing.harmonize import apply_reference, bipolar, load_harmonized, load_qc
from eegtda.schemas import ARTIFACT_FLAGS, WINDOW_COLUMNS
from eegtda.utils.files import whole
from eegtda.windows.background import suppression_fraction
from eegtda.windows.subepochs import clean_subepochs, mask_to_str, subepoch_plan
from eegtda.windows.windowing import make_window_table


def windows_for_recording(cfg: Config, patient_id: str, row) -> pd.DataFrame:  # noqa: ANN001
    rid = str(row.recording_id)
    data, meta = load_harmonized(cfg, rid)
    qc, sfreq = load_qc(cfg, rid), float(meta["sfreq_hz"])
    table = make_window_table(rid, data.shape[1], sfreq, cfg.windows.length_s, float(row.days_from_arrest))
    n = int(round(cfg.windows.length_s * sfreq))
    plan = subepoch_plan(cfg, n, sfreq)
    cols: dict[str, list] = {k: [] for k in ("artifact_flags", "n_clean", "clean_mask", "suppression_fraction", "amplitude_rms_uv")}
    for w in table.itertuples(index=False):
        raw = np.asarray(data[:, int(w.start_sample) : int(w.start_sample) + n], dtype=np.float64)
        x = apply_reference(raw, cfg.preprocessing.reference)
        flags: Counter[str]
        mask, flags = clean_subepochs(x, sfreq, plan, cfg.windows.artifact, qc, float(w.start_s))
        cols["artifact_flags"].append(";".join(f for f in ARTIFACT_FLAGS if flags[f]))
        cols["n_clean"].append(int(mask.sum()))
        cols["clean_mask"].append(mask_to_str(mask))
        cols["suppression_fraction"].append(suppression_fraction(bipolar(raw), sfreq, cfg.windows.background))
        # median over channels: robust to a few artifact channels
        cols["amplitude_rms_uv"].append(float(np.median(np.sqrt((x**2).mean(axis=1)))))
    for k, v in cols.items():
        table[k] = v
    table["n_subepochs"], table["k"] = plan.n_max, plan.k
    table["usable"] = table["n_clean"].astype(np.int64) >= plan.k
    table["patient_id"], table["file_order"] = patient_id, int(row.file_order)
    return table


def run(cfg: Config, patient_id: str | None = None) -> None:
    assert patient_id is not None, "per-patient stage"
    paths = Paths.from_config(cfg)
    rec = index_recordings(cfg)
    rec = rec[(rec["patient_id"] == patient_id) & rec["analysed"]].sort_values("file_order")
    tables = []
    for row in rec.itertuples(index=False):
        rid = str(row.recording_id)
        if paths.harmonized_meta(rid).exists():
            tables.append(windows_for_recording(cfg, patient_id, row))
        elif not paths.harmonized_skip(rid).exists():  # Stage 1 neither cleaned it nor said why not
            raise RuntimeError("Stage 1 has not finished this patient")
    out = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame({c: [] for c in WINDOW_COLUMNS})
    out["window_id"] = np.arange(len(out), dtype=np.int64)
    with whole(paths.windows(patient_id)) as f:
        out[list(WINDOW_COLUMNS)].reset_index(drop=True).to_parquet(f, index=False)
