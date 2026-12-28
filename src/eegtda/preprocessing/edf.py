"""Minimal EDF / EDF+ reader: header plus memory-mapped, per-channel, per-time-span access.

Why not MNE: files range from seconds to 24 h, EEG channels sit at their own sampling rate next to
1-5 Hz auxiliary channels, and only 19 of up to 33 signals are needed. This reads exactly the
requested channel and time span from disk and never resamples. The EDF+ annotation channel is
listed but not readable as a signal.

Physical value = (digital - dmin) * (pmax - pmin) / (dmax - dmin) + pmin, in the channel's own
dimension (`EdfSignal.dim`); convert with `preprocessing.channels.unit_scale_to_uv`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ANNOTATION_LABEL = "EDF Annotations"


class EdfError(ValueError):
    """The file is not a readable EDF."""


@dataclass(frozen=True)
class EdfSignal:
    label: str
    dim: str
    pmin: float
    pmax: float
    dmin: float
    dmax: float
    prefilter: str
    n_per_record: int
    offset_in_record: int  # samples before this signal inside one data record

    @property
    def is_annotation(self) -> bool:
        return self.label == ANNOTATION_LABEL


def _field(buf: bytes, start: int, length: int) -> str:
    return buf[start : start + length].decode("latin-1").strip()  # "\xb5V" is common; ASCII would lose the unit


def _num(text: str, what: str) -> float:
    try:
        return float(text)
    except ValueError as exc:
        raise EdfError(f"header field {what!r} is not numeric") from exc


def _time_of_day_s(text: str) -> float:
    """Header start time 'hh.mm.ss' -> seconds since midnight; NaN if it is not a plausible time.
    The start DATE is deliberately never read: dates are shifted per patient in this dataset."""
    try:
        h, m, sec = (int(v) for v in text.split("."))
    except ValueError:
        return float("nan")
    return float(h * 3600 + m * 60 + sec) if 0 <= h < 24 and 0 <= m < 60 and 0 <= sec < 60 else float("nan")


class EdfFile:
    """Header is parsed on construction; samples are read lazily from a memory map."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        size = self.path.stat().st_size
        with open(self.path, "rb") as fh:
            fixed = fh.read(256)
            if len(fixed) < 256:
                raise EdfError("file shorter than the 256-byte EDF header")
            ns = int(_num(_field(fixed, 252, 4), "n_signals"))
            if ns < 1:
                raise EdfError("no signals")
            ext = fh.read(256 * ns)
            if len(ext) < 256 * ns:
                raise EdfError("truncated signal header")

        reserved = _field(fixed, 192, 44)
        self.variant = "EDF+C" if reserved.startswith("EDF+C") else "EDF+D" if reserved.startswith("EDF+D") else "EDF"
        if self.variant == "EDF+D":
            raise EdfError("discontinuous EDF+D is not supported (none in the dataset profile)")
        self.header_bytes = int(_num(_field(fixed, 184, 8), "header_bytes"))
        self.record_duration_s = _num(_field(fixed, 244, 8), "record_duration")
        if self.record_duration_s <= 0:
            raise EdfError("record duration must be positive")

        widths = [16, 80, 8, 8, 8, 8, 8, 80, 8, 32]
        starts, acc = [], 0
        for w in widths:
            starts.append(acc)
            acc += w * ns

        def col(k: int) -> list[str]:
            return [_field(ext, starts[k] + i * widths[k], widths[k]) for i in range(ns)]

        labels, dims, pmin, pmax, dmin, dmax, pre, nper = (col(i) for i in (0, 2, 3, 4, 5, 6, 7, 8))
        n_per = [int(_num(x, "samples_per_record")) for x in nper]
        offsets = np.concatenate([[0], np.cumsum(n_per)[:-1]]).tolist()
        self.signals = [
            EdfSignal(
                labels[i], dims[i], _num(pmin[i], "pmin"), _num(pmax[i], "pmax"),
                _num(dmin[i], "dmin"), _num(dmax[i], "dmax"), pre[i], n_per[i], int(offsets[i]),
            )
            for i in range(ns)
        ]  # fmt: skip
        self.record_samples = int(sum(n_per))

        declared = int(_num(_field(fixed, 236, 8), "n_records"))
        available = (size - self.header_bytes) // (2 * self.record_samples) if self.record_samples else 0
        self.truncated = 0 <= declared > available
        self.n_records = available if declared < 0 else min(declared, available)
        self.start_time_of_day_s = _time_of_day_s(_field(fixed, 176, 8))
        self._by_label: dict[str, EdfSignal] = {}
        for s in self.signals:
            self._by_label.setdefault(s.label, s)  # first one wins for duplicated labels

    # ---- structure ----------------------------------------------------------------------------
    @property
    def labels(self) -> list[str]:
        return [s.label for s in self.signals if not s.is_annotation]

    @property
    def duration_s(self) -> float:
        return self.n_records * self.record_duration_s

    def signal(self, label: str) -> EdfSignal:
        try:
            return self._by_label[label]
        except KeyError as exc:
            raise EdfError(f"no channel {label!r}") from exc

    def sampling_rate(self, label: str) -> float:
        return self.signal(label).n_per_record / self.record_duration_s

    # ---- samples ------------------------------------------------------------------------------
    def n_samples(self, label: str) -> int:
        return self.n_records * self.signal(label).n_per_record

    def read_samples(self, label: str, start: int, stop: int) -> np.ndarray:
        """float32 samples [start, stop) of one channel (indices clipped to the file), in the
        channel's own physical dimension."""
        sig = self.signal(label)
        if sig.is_annotation:
            raise EdfError("the annotation channel has no sample values")
        n = sig.n_per_record
        start, stop = max(int(start), 0), min(int(stop), self.n_records * n)
        if stop <= start:
            return np.empty(0, dtype=np.float32)
        r0, r1 = start // n, -(-stop // n)
        mm = np.memmap(self.path, dtype="<i2", mode="r", offset=self.header_bytes,
                       shape=(self.n_records, self.record_samples))  # fmt: skip
        block = np.asarray(mm[r0:r1, sig.offset_in_record : sig.offset_in_record + n])
        del mm
        x = block.reshape(-1).astype(np.float64)[start - r0 * n : stop - r0 * n]
        if sig.dmax == sig.dmin:
            raise EdfError("the header gives no voltage scale")
        gain = (sig.pmax - sig.pmin) / (sig.dmax - sig.dmin)
        return ((x - sig.dmin) * gain + sig.pmin).astype(np.float32)

    def read(self, label: str, start_s: float = 0.0, stop_s: float | None = None) -> np.ndarray:
        """float32 samples between start_s and stop_s (clipped to the file)."""
        fs = self.sampling_rate(label)
        stop_s = self.duration_s if stop_s is None else min(stop_s, self.duration_s)
        return self.read_samples(label, int(round(start_s * fs)), int(round(stop_s * fs)))
