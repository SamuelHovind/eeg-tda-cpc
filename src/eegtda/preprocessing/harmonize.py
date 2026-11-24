"""Stage 1: one EDF -> one (19, T) float32 array in microvolts at the target rate.

Per recording, channel by channel (so memory stays bounded for 24 h files):
  EDF read at the channel's own rate -> unit to uV -> anti-aliased resample to
  `preprocessing.target_sfreq_hz` -> zero-phase band-pass -> notch at 50 and 60 Hz.

Deliberately NOT done here:
  * per-patient z-scoring: dwPLI is already invariant to per-channel amplitude, and absolute
    voltage defines suppression and carries prognostic information;
  * re-referencing: the scheme is a locked decision (`reference`) taken after the pilot, and it is
    a cheap linear operation, so Stages 2-3 apply it with `apply_reference` when they load data.
    Stage 1 therefore stores the signal in the recording's own reference and never has to be
    re-run when that decision is made.

Recordings without all 19 scalp channels (`eeg_complete` False in recordings.parquet) are not
written; the count is logged and they are absent downstream (reported by CPC in Stage 0/6).
Dataset notes (see docs/dataset.md): a patient has several EDF files, ordered by `file_order`;
time between files is only known at day resolution, so each file is harmonized on its own and
file boundaries are gaps downstream.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos

from eegtda.cohort.metadata import index_recordings
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.preprocessing.channels import map_channel_names, missing_channels, unit_scale_to_uv
from eegtda.preprocessing.edf import EdfError, EdfFile
from eegtda.preprocessing.resample import ResampleError, resample_channel
from eegtda.schemas import CHANNELS_1020, NEIGHBOURS_1020
from eegtda.utils.logging import get_logger

log = get_logger("preprocessing.harmonize")

NOTCH_Q = 35.0


class HarmonizeError(ValueError):
    """A recording cannot be harmonized; `reason` is a short code, counted not named."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def apply_reference(data: np.ndarray, scheme: str) -> np.ndarray:
    """Re-reference a (19, T) array in CHANNELS_1020 order (decision `reference`).

    `average`: subtract the mean over the 19 channels. `laplacian`: subtract the mean of each
    channel's nearest scalp neighbours (schemas.NEIGHBOURS_1020). A1/A2 never enter.
    """
    if data.shape[0] != len(CHANNELS_1020):
        raise ValueError(f"expected {len(CHANNELS_1020)} channels, got {data.shape[0]}")
    if scheme == "average":
        return data - data.mean(axis=0, keepdims=True)
    if scheme == "laplacian":
        idx = {c: i for i, c in enumerate(CHANNELS_1020)}
        out = np.empty_like(data)
        for c, nb in NEIGHBOURS_1020.items():
            out[idx[c]] = data[idx[c]] - data[[idx[n] for n in nb]].mean(axis=0)
        return out
    raise ValueError(f"unknown reference scheme {scheme!r}")


def _filters(cfg: Config) -> list[np.ndarray]:
    fs = cfg.preprocessing.target_sfreq_hz
    lo, hi = cfg.preprocessing.bandpass_hz
    sos = [butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")]
    for f0 in cfg.preprocessing.notch_hz:
        if f0 < fs / 2:
            b, a = iirnotch(f0, NOTCH_Q, fs=fs)
            sos.append(tf2sos(b, a))
    return sos


def harmonize_recording(cfg: Config, edf_path: str | Path, out_path: Path, meta_path: Path) -> dict[str, Any]:
    """Harmonize one EDF; writes `out_path` (.npy) and `meta_path` (.json). Returns the metadata."""
    try:
        edf = EdfFile(edf_path)
    except EdfError as exc:
        raise HarmonizeError("unreadable_edf") from exc
    try:
        mapping = map_channel_names(edf.labels, cfg.dataset.channel_aliases)
    except ValueError as exc:
        raise HarmonizeError("duplicate_channel_mapping") from exc
    if missing_channels(mapping):
        raise HarmonizeError("incomplete_layout")
    by_canon = {canon: raw for raw, canon in mapping.items()}

    target = cfg.preprocessing.target_sfreq_hz
    sos_chain = _filters(cfg)
    rows, rates, units = [], {}, {}
    for canon in CHANNELS_1020:
        raw = by_canon[canon]
        scale = unit_scale_to_uv(edf.signal(raw).dim)
        if not np.isfinite(scale):
            raise HarmonizeError("unknown_unit")
        try:
            y = resample_channel(edf, raw, scale, target, passband_hz=cfg.preprocessing.bandpass_hz[1])
        except ResampleError as exc:
            raise HarmonizeError("unsupported_rate") from exc
        if y.size < 64:
            raise HarmonizeError("too_short")
        y64 = y.astype(np.float64)
        for sos in sos_chain:
            y64 = sosfiltfilt(sos, y64)
        rows.append(y64.astype(np.float32))
        rates[canon], units[canon] = edf.sampling_rate(raw), edf.signal(raw).dim
    n = {r.size for r in rows}
    if len(n) != 1:
        raise HarmonizeError("channel_length_mismatch")
    data = np.stack(rows)
    if not np.isfinite(data).all():
        raise HarmonizeError("non_finite_samples")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, data)
    meta = {
        "channels": list(CHANNELS_1020),
        "sfreq_hz": target,
        "n_samples": int(data.shape[1]),
        "duration_s": data.shape[1] / target,
        "source_rate_hz": sorted(set(rates.values())),
        "source_units": sorted(set(units.values())),
        "source_truncated": bool(edf.truncated),
        "bandpass_hz": list(cfg.preprocessing.bandpass_hz),
        "notch_hz": [f for f in cfg.preprocessing.notch_hz if f < target / 2],
        "reference": "recording (none applied)",
        "unit": "uV",
    }
    meta_path.write_text(json.dumps(meta, indent=1))
    return meta


def load_harmonized(cfg: Config, recording_id: str, mmap: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
    """(19, T) float32 uV (memory-mapped by default) and its metadata."""
    paths = Paths.from_config(cfg)
    data = np.load(paths.harmonized(recording_id), mmap_mode="r" if mmap else None)
    return data, json.loads(paths.harmonized_meta(recording_id).read_text())


def harmonize_patient(cfg: Config, patient_id: str) -> list[Path]:
    """Harmonize every recording of the patient (recordings.parquet, by file_order). Returns the
    written .npy paths. Skips (and counts by reason) recordings that cannot be harmonized."""
    paths = Paths.from_config(cfg)
    rec = index_recordings(cfg)
    rec = rec[rec["patient_id"] == patient_id].sort_values("file_order")
    written: list[Path] = []
    skipped: dict[str, int] = {}
    for r in rec.itertuples(index=False):
        if not r.eeg_complete:
            skipped["incomplete_layout"] = skipped.get("incomplete_layout", 0) + 1
            continue
        out = paths.harmonized(str(r.recording_id))
        try:
            harmonize_recording(cfg, r.edf_path, out, paths.harmonized_meta(str(r.recording_id)))
            written.append(out)
        except HarmonizeError as exc:
            skipped[exc.reason] = skipped.get(exc.reason, 0) + 1
    if skipped:
        log.warning("Stage 1: %d of %d recording(s) not written, by reason: %s", sum(skipped.values()), len(rec), skipped)
    return written
