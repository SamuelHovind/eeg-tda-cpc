"""Stage 2 entry point (per patient), pipeline v2: windows at two scales with sub-epoch QC.

For every harmonized recording of the patient, in file_order, and for each scale ("primary" =
`window_length_s`, "variability" = `variability_window_s`): cut non-overlapping windows,
re-reference each window with the locked scheme, check every sub-epoch of every band
(windows/subepochs.py) and describe the background of the whole window (absolute uV rules).
Windows never span two files.

A window is `usable_{band}` when at least K of its sub-epochs are clean; `is_valid` is usability in
the primary band. Suppressed windows are kept and flagged by `background_class`; whether they enter
the analysis is a sensitivity question, not a QC one.

Output: Paths.windows(patient_id), columns `schemas.window_columns(bands)`.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from eegtda.cohort.metadata import index_recordings
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.preprocessing.harmonize import apply_reference, load_harmonized, load_qc
from eegtda.schemas import ARTIFACT_FLAGS, window_columns
from eegtda.utils.logging import get_logger
from eegtda.windows.background import (
    CHANNEL_RULES,
    background_features,
    local_ptp,
    median_channel_rms_uv,
)
from eegtda.windows.subepochs import SubEpochPlan, clean_subepochs, mask_to_str, subepoch_plan
from eegtda.windows.windowing import SCALES, make_window_table, window_lengths

log = get_logger("windows.stage")


def _bands(cfg: Config) -> list[str]:
    primary = str(cfg.decisions.get("band"))
    bands = list(cfg.connectivity.bands_hz)
    if primary not in bands:
        raise ValueError(f"primary band {primary!r} not in connectivity.bands_hz {bands}")
    return [primary] + [b for b in bands if b != primary]


def windows_for_recording(cfg: Config, patient_id: str, row) -> pd.DataFrame:  # noqa: ANN001
    scheme = str(cfg.decisions.get("reference"))
    rule = str(cfg.decisions.get("background_channel_rule"))
    bands = _bands(cfg)
    data, meta = load_harmonized(cfg, str(row.recording_id))
    qc = load_qc(cfg, str(row.recording_id))
    sfreq = float(meta["sfreq_hz"])
    tables = []
    for scale, length_s in window_lengths(cfg).items():
        table = make_window_table(
            str(row.recording_id), data.shape[1], sfreq, length_s, scale,
            days_from_arrest=float(row.days_from_arrest), start_time_of_day_s=meta.get("start_time_of_day_s"),
        )  # fmt: skip
        n_win_samples = int(round(length_s * sfreq))
        plans: dict[str, SubEpochPlan] = {
            b: subepoch_plan(cfg, b, n_win_samples, sfreq) for b in bands
        }
        cols: dict[str, list] = {
            k: []
            for k in ("artifact_flags", "background_class", "suppression_fraction", "n_bursts", "amplitude_rms_uv")
            + tuple(f"{k}_{r}" for k in ("background_class", "suppression_fraction") for r in CHANNEL_RULES)
        }
        for b in bands:
            for k in ("n_clean", "clean_mask"):
                cols[f"{k}_{b}"] = []
        for w in table.itertuples(index=False):
            s0 = int(w.start_sample)
            x = apply_reference(
                np.asarray(data[:, s0 : s0 + n_win_samples], dtype=np.float64), scheme
            )
            raised: Counter[str] = Counter()
            for b, plan in plans.items():
                mask, flags = clean_subepochs(
                    x, sfreq, plan, cfg.windows.artifact, qc, float(w.start_s)
                )
                raised.update(flags)
                cols[f"n_clean_{b}"].append(int(mask.sum()))
                cols[f"clean_mask_{b}"].append(mask_to_str(mask))
            cols["artifact_flags"].append(";".join(f for f in ARTIFACT_FLAGS if raised[f]))
            ptp = local_ptp(x, sfreq, cfg.windows.background)
            feats = {r: background_features(x, sfreq, cfg.windows.background, r, ptp) for r in CHANNEL_RULES}
            for r, feat in feats.items():
                cols[f"background_class_{r}"].append(feat["background_class"])
                cols[f"suppression_fraction_{r}"].append(feat["suppression_fraction"])
            cols["background_class"].append(feats[rule]["background_class"])
            cols["suppression_fraction"].append(feats[rule]["suppression_fraction"])
            cols["n_bursts"].append(feats[rule]["n_bursts"])
            cols["amplitude_rms_uv"].append(median_channel_rms_uv(x))
        for k, v in cols.items():
            table[k] = v
        for b, plan in plans.items():
            table[f"n_subepochs_{b}"] = plan.n_max
            table[f"k_{b}"] = plan.k
            table[f"n_clean_{b}"] = table[f"n_clean_{b}"].astype(np.int64)
            table[f"usable_{b}"] = table[f"n_clean_{b}"] >= plan.k
        table["is_valid"] = table[f"usable_{bands[0]}"].astype(bool)
        table["patient_id"] = patient_id
        table["file_order"] = int(row.file_order)
        table["background_channel_rule"] = rule
        table["sedation_status"] = "unknown"
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def run(cfg: Config, patient_id: str | None = None) -> None:
    assert patient_id is not None, "per-patient stage"
    paths = Paths.from_config(cfg)
    columns = list(window_columns(_bands(cfg)))
    rec = index_recordings(cfg)
    rec = rec[(rec["patient_id"] == patient_id) & rec["analysed"]].sort_values("file_order")
    tables, missing = [], 0
    for row in rec.itertuples(index=False):
        if not paths.harmonized(str(row.recording_id)).exists():
            missing += 1  # not harmonized in Stage 1 (e.g. incomplete layout)
            continue
        tables.append(windows_for_recording(cfg, patient_id, row))
    if tables:
        out = pd.concat(tables, ignore_index=True)
        out["_scale"] = out["scale"].map({s: i for i, s in enumerate(SCALES)})
        out = out.sort_values(["_scale", "file_order", "start_s"], kind="stable").drop(
            columns="_scale"
        )
    else:
        out = pd.DataFrame({c: [] for c in columns})
    out["window_id"] = np.arange(len(out), dtype=np.int64)
    out = out[columns].reset_index(drop=True)
    paths.windows(patient_id).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(paths.windows(patient_id), index=False)
    prim = out[out["scale"] == "primary"] if len(out) else out
    log.info(
        "Stage 2: %d primary window(s) (%d usable), %d variability window(s), from %d recording(s) "
        "(%d without harmonized data)",
        len(prim), int(prim["is_valid"].sum()) if len(prim) else 0, len(out) - len(prim), len(tables), missing,
    )  # fmt: skip
