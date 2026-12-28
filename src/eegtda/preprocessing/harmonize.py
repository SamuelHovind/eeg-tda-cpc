"""Stage 1: one EDF -> one (19, T) float32 array in microvolts at the target rate.

Per recording, channel by channel (so memory stays bounded for 24 h files):
  EDF read at the channel's own rate -> unit to uV -> anti-aliased resample to
  `preprocessing.target_sfreq_hz` -> zero-phase band-pass -> notch at 50 and 60 Hz.

Deliberately NOT done here:
  * per-patient z-scoring: dwPLI is already invariant to per-channel amplitude, and absolute
    voltage defines suppression and carries prognostic information;
  * re-referencing: Stages 2-3 do it with `apply_reference` when they load the data.

Only recordings in the Stage 0 analysis set (`analysed` in recordings.parquet: days 1-2, all 19
scalp channels, not a duplicate copy) are written; the others are counted by reason in the log,
are absent downstream, and appear by CPC group in the Stage 0 flow table.
Dataset notes (see docs/dataset.md): a patient has several EDF files, ordered by `file_order`;
time between files is only known at day resolution, so each file is harmonized on its own and
file boundaries are gaps downstream.
"""

from __future__ import annotations

import json
import warnings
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
from eegtda.utils.compat import zip_strict
from eegtda.utils.logging import get_logger

log = get_logger("preprocessing.harmonize")

NOTCH_Q = 35.0
QC_BIN_S = 5.0  # resolution of the QC series saved next to every harmonized recording
MAINS_HALF_WIDTH_HZ = 1.0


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


BIPOLAR = tuple((CHANNELS_1020.index(a), CHANNELS_1020.index(b)) for chain in (
    "Fp1 F7 T7 P7 O1", "Fp1 F3 C3 P3 O1", "Fz Cz Pz", "Fp2 F4 C4 P4 O2", "Fp2 F8 T8 P8 O2")
    for a, b in zip(chain.split(), chain.split()[1:]))  # fmt: skip


def bipolar(data: np.ndarray) -> np.ndarray:
    """(18, T) differences between neighbouring electrodes from front to back."""
    a, b = np.array(BIPOLAR).T
    return data[a] - data[b]


def _filters(cfg: Config) -> list[np.ndarray]:
    fs = cfg.preprocessing.target_sfreq_hz
    lo, hi = cfg.preprocessing.bandpass_hz
    sos = [butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")]
    for f0 in cfg.preprocessing.notch_hz:
        if f0 < fs / 2:
            b, a = iirnotch(f0, NOTCH_Q, fs=fs)
            sos.append(tf2sos(b, a))
    return sos


def mains_series(y: np.ndarray, fs: float, lines_hz: list[float], bin_s: float = QC_BIN_S) -> tuple[np.ndarray, np.ndarray]:
    """Per full `bin_s` bin, on the resampled signal BEFORE the band-pass and notch: (power within +-1 Hz
    of the mains frequencies / (that + power in 1-45 Hz), RMS of the mains in uV)."""
    n = int(round(bin_s * fs))
    k = y.size // n
    if k == 0:
        return np.empty(0), np.empty(0)
    seg, w = y[: k * n].reshape(k, n).astype(np.float64), np.hanning(n)
    pw = np.abs(np.fft.rfft((seg - seg.mean(axis=1, keepdims=True)) * w, axis=1)) ** 2
    f = np.fft.rfftfreq(n, 1 / fs)
    line = np.zeros(f.size, dtype=bool)
    for f0 in lines_hz:
        line |= np.abs(f - f0) <= MAINS_HALF_WIDTH_HZ
    p_line, p_in = pw[:, line].sum(axis=1), pw[:, (f >= 1.0) & (f <= 45.0)].sum(axis=1)
    return p_line / np.maximum(p_line + p_in, 1e-30), np.sqrt(2 * p_line / (n * (w**2).sum()))


def harmonize_recording(cfg: Config, edf_path: str | Path, out_path: Path, meta_path: Path,
                        qc_path: Path | None = None) -> dict[str, Any]:  # fmt: skip
    """Harmonize one EDF; writes `out_path` (.npy), `meta_path` (.json) and `qc_path` (.qc.npz:
    per-5 s `flat_fraction` of channels, `mains_ratio` and `mains_uv`). Returns the metadata."""
    qc_path = qc_path or out_path.with_name(out_path.stem + ".qc.npz")
    try:
        edf = EdfFile(edf_path)
    except (EdfError, ValueError) as exc:  # not OSError: a lost drive must not count as a bad file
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
    flat_rows, mains_rows = [], []
    lines = [f for f in cfg.preprocessing.notch_hz if f < target / 2]
    for canon in CHANNELS_1020:
        raw = by_canon[canon]
        scale = unit_scale_to_uv(edf.signal(raw).dim)
        if not np.isfinite(scale):
            raise HarmonizeError("unknown_unit")
        flat_chunks: list[np.ndarray] = []
        try:
            y = resample_channel(edf, raw, scale, target, passband_hz=cfg.preprocessing.bandpass_hz[1],
                                 flat_out=flat_chunks, flat_bin_s=QC_BIN_S)  # fmt: skip
        except ResampleError as exc:
            raise HarmonizeError("unsupported_rate") from exc
        except EdfError as exc:
            raise HarmonizeError("unreadable_edf") from exc
        if y.size < 64:
            raise HarmonizeError("too_short")
        flat_rows.append(np.concatenate(flat_chunks))
        mains_rows.append(np.stack(mains_series(y, target, lines)))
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
    n_bins = -(-data.shape[1] // int(round(QC_BIN_S * target)))
    flat = np.zeros((len(flat_rows), n_bins))  # a bin that could not be assessed counts as not flat
    mains = np.full((len(mains_rows), 2, n_bins), np.nan)
    for i, (f, m) in enumerate(zip_strict(flat_rows, mains_rows)):
        flat[i, : min(f.size, n_bins)] = f[:n_bins]
        mains[i, :, : min(m.shape[1], n_bins)] = m[:, :n_bins]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, data)
    with warnings.catch_warnings():  # a recording shorter than one 5 s bin has no mains estimate
        warnings.simplefilter("ignore", RuntimeWarning)
        mains_median = np.nanmedian(mains, axis=0)
    np.savez(qc_path, flat_fraction=flat.mean(axis=0), mains_ratio=mains_median[0], mains_uv=mains_median[1], bin_s=QC_BIN_S)
    meta = {
        "start_time_of_day_s": None if not np.isfinite(edf.start_time_of_day_s) else edf.start_time_of_day_s,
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


def load_qc(cfg: Config, recording_id: str) -> dict[str, np.ndarray]:
    """Per-5 s series written by Stage 1: `flat_fraction`, `mains_ratio` and `mains_uv` (NaN where unknown)."""
    with np.load(Paths.from_config(cfg).harmonized_qc(recording_id)) as z:
        return {k: z[k] for k in z.files}


def harmonize_patient(cfg: Config, patient_id: str) -> list[Path]:
    """Harmonize every recording of the patient (recordings.parquet, by file_order). Returns the
    written .npy paths. Skips (and counts by reason) recordings that cannot be harmonized."""
    paths = Paths.from_config(cfg)
    rec = index_recordings(cfg)
    rec = rec[rec["patient_id"] == patient_id].sort_values("file_order")
    written: list[Path] = []
    skipped: dict[str, int] = {}
    for r in rec.itertuples(index=False):
        if not r.analysed:
            reason = (
                "outside_analysis_days" if not r.in_analysis_days
                else "incomplete_layout" if not r.eeg_complete
                else "duplicate"
            )  # fmt: skip
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        out, note = paths.harmonized(str(r.recording_id)), paths.harmonized_skip(str(r.recording_id))
        note.unlink(missing_ok=True)
        try:
            harmonize_recording(cfg, r.edf_path, out, paths.harmonized_meta(str(r.recording_id)))
            written.append(out)
        except HarmonizeError as exc:
            skipped[exc.reason] = skipped.get(exc.reason, 0) + 1
            note.parent.mkdir(parents=True, exist_ok=True)
            note.write_text(json.dumps({"reason": exc.reason}), encoding="utf-8")  # for cohort/data_use.py
    if skipped:
        log.warning("Stage 1: %d of %d recording(s) not written, by reason: %s", sum(skipped.values()), len(rec), skipped)
    return written
