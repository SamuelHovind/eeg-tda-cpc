#!/usr/bin/env python3
"""Aggregate check of declared sampling rates against the signal, for a folder of EDF files.

SINGLE FILE, no repo and no install needed: copy just this file next to your data and run it.
Requires Python 3.9+ and numpy (no scipy, no mne).

For a random sample of EDFs per declared EEG rate it reports, as COUNTS ONLY (cells under 5 are
shown as "<5"; no file names, IDs, dates or sample values are printed):
  * header rate vs the rate in the JSON sidecar next to the file (if present)
  * where mains interference sits in the signal, i.e. which true rate would put it at 50/60 Hz

If a file declares rate D but was really sampled at R, mains (f = 50 or 60 Hz) appears at
f * D / R in the declared time base. Notch-filtered recordings show no peak ("none"): the check is
then silent about them, it does not pass them.

Usage:
    python check_sampling_rate.py <folder> [--per-rate 25] [--seconds 60] [--seed 1]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover
    sys.exit("This script needs numpy:  python -m pip install numpy")

CANONICAL = {c.casefold() for c in (
    "Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2".split())}  # fmt: skip
ALIASES = {"t3": "t7", "t4": "t8", "t5": "p7", "t6": "p8"}  # old -> modern 10-20 names
CANDIDATE_RATES_HZ = (250.0, 256.0, 500.0, 512.0, 1000.0, 1024.0, 2000.0, 2048.0)
LINE_FREQS_HZ = (50.0, 60.0)
MIN_APPARENT_HZ = 20.0  # below this a "line" could be an EEG rhythm
DETECTION_DB = 10.0
MIN_CELL = 5


# ---- EDF ------------------------------------------------------------------------------------
class EdfError(ValueError):
    pass


def _field(buf: bytes, start: int, length: int) -> str:
    return buf[start : start + length].decode("ascii", errors="replace").strip()


class Edf:
    """Header and per-channel reads (memory-mapped; reads only the requested channel and span)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        size = path.stat().st_size
        with open(path, "rb") as fh:
            fixed = fh.read(256)
            if len(fixed) < 256:
                raise EdfError("short header")
            try:
                ns = int(_field(fixed, 252, 4))
                self.record_dur = float(_field(fixed, 244, 8))
                self.header_bytes = int(_field(fixed, 184, 8))
                declared = int(_field(fixed, 236, 8))
            except ValueError as exc:
                raise EdfError("bad header field") from exc
            ext = fh.read(256 * ns)
        if ns < 1 or len(ext) < 256 * ns or self.record_dur <= 0:
            raise EdfError("bad header")
        widths = [16, 80, 8, 8, 8, 8, 8, 80, 8, 32]
        starts, acc = [], 0
        for w in widths:
            starts.append(acc)
            acc += w * ns

        def col(k: int) -> list[str]:
            return [_field(ext, starts[k] + i * widths[k], widths[k]) for i in range(ns)]

        try:
            self.labels = col(0)
            self.pmin, self.pmax = [float(v) for v in col(3)], [float(v) for v in col(4)]
            self.dmin, self.dmax = [float(v) for v in col(5)], [float(v) for v in col(6)]
            self.n_per = [int(v) for v in col(8)]
        except ValueError as exc:
            raise EdfError("bad signal header") from exc
        self.offsets = np.concatenate([[0], np.cumsum(self.n_per)[:-1]]).astype(int)
        self.record_samples = int(sum(self.n_per))
        avail = (size - self.header_bytes) // (2 * self.record_samples) if self.record_samples else 0
        self.n_records = avail if declared < 0 else min(declared, avail)

    @property
    def duration_s(self) -> float:
        return self.n_records * self.record_dur

    def rate(self, i: int) -> float:
        return self.n_per[i] / self.record_dur

    def read(self, i: int, start_s: float, stop_s: float) -> np.ndarray:
        stop_s = min(stop_s, self.duration_s)
        r0, r1 = max(int(start_s // self.record_dur), 0), int(np.ceil(stop_s / self.record_dur))
        if r1 <= r0:
            return np.empty(0)
        mm = np.memmap(self.path, dtype="<i2", mode="r", offset=self.header_bytes,
                       shape=(self.n_records, self.record_samples))  # fmt: skip
        blk = np.asarray(mm[r0:r1, self.offsets[i] : self.offsets[i] + self.n_per[i]]).reshape(-1)
        del mm
        d = self.dmax[i] - self.dmin[i]
        gain = (self.pmax[i] - self.pmin[i]) / d if d else 1.0
        return (blk.astype(np.float64) - self.dmin[i]) * gain + self.pmin[i]


def scalp_channels(labels: list[str]) -> dict[int, str]:
    """index -> canonical (lower-case) name for 10-20 scalp channels; first label wins on clashes."""
    out: dict[int, str] = {}
    seen: set[str] = set()
    for i, lab in enumerate(labels):
        k = lab.strip().casefold()
        k = k[:-4] if k.endswith("-ref") else k
        k = ALIASES.get(k, k)
        if k in CANONICAL and k not in seen:
            out[i] = k
            seen.add(k)
    return out


# ---- mains-line position check --------------------------------------------------------------
def welch_psd(x: np.ndarray, fs: float, nperseg: int) -> tuple[np.ndarray, np.ndarray]:
    win = np.hanning(nperseg)
    step = nperseg // 2
    acc, n = 0.0, 0
    for s in range(0, x.size - nperseg + 1, step):
        seg = x[s : s + nperseg]
        acc = acc + np.abs(np.fft.rfft((seg - seg.mean()) * win)) ** 2
        n += 1
    return np.fft.rfftfreq(nperseg, 1 / fs), acc / max(n, 1)


def prominence_db(f: np.ndarray, p: np.ndarray, centre: float, half_width: float = 0.25) -> float:
    peak = (f >= centre - half_width) & (f <= centre + half_width)
    side = ((f >= centre - 4.0) & (f <= centre - 1.5)) | ((f >= centre + 1.5) & (f <= centre + 4.0))
    if not peak.any() or side.sum() < 4:
        return float("nan")
    return float(10 * np.log10(p[peak].max() / max(np.median(p[side]), 1e-30)))


def psd(x: np.ndarray, declared: float) -> tuple[np.ndarray, np.ndarray] | None:
    x = x[np.isfinite(x)]
    nperseg = int(min(declared * 16, x.size // 4)) if x.size else 0  # ~0.06 Hz resolution
    return welch_psd(x, declared, nperseg) if nperseg >= 64 else None


def top_peak(f: np.ndarray, p: np.ndarray, declared: float, min_db: float = 12.0) -> float | None:
    """Frequency (Hz, declared time base) of the most prominent narrow-band peak between 20 Hz and
    90% of Nyquist, or None. Prominence is against the mean log-power 1.5-4 Hz either side."""
    logp = 10 * np.log10(np.maximum(p, 1e-30))
    df = float(f[1] - f[0])
    k1, k2 = int(round(1.5 / df)), int(round(4.0 / df))
    n = f.size
    cs = np.concatenate([[0.0], np.cumsum(logp)])
    i = np.arange(n)
    a, b = np.clip(i - k2, 0, n), np.clip(i - k1, 0, n)
    c, d = np.clip(i + k1 + 1, 0, n), np.clip(i + k2 + 1, 0, n)
    cnt = (b - a) + (d - c)
    base = ((cs[b] - cs[a]) + (cs[d] - cs[c])) / np.maximum(cnt, 1)
    ok = (f >= 20.0) & (f <= 0.9 * declared / 2) & (cnt >= 1.6 * (k2 - k1))
    if not ok.any():
        return None
    prom = np.where(ok, logp - base, -np.inf)
    j = int(np.argmax(prom))
    return float(f[j]) if prom[j] >= min_db else None


def hypotheses(x: np.ndarray, declared: float) -> list[tuple[float, float, float, float]]:
    """(true_rate, line_hz, apparent_hz, prominence_db), strongest first."""
    spec = psd(x, declared)
    return hypotheses_from_psd(*spec, declared) if spec else []


def hypotheses_from_psd(f: np.ndarray, p: np.ndarray, declared: float) -> list[tuple[float, float, float, float]]:
    out = []
    for r in sorted({*CANDIDATE_RATES_HZ, float(declared)}):
        for line in LINE_FREQS_HZ:
            apparent = line * declared / r
            if apparent < MIN_APPARENT_HZ or apparent > declared / 2 - 6.0:
                continue
            db = prominence_db(f, p, apparent)
            if db == db:
                out.append((r, line, apparent, db))
    return sorted(out, key=lambda h: -h[3])


def verdict(hyps: list[tuple[float, float, float, float]], declared: float) -> str:
    """declared | other:R | harmonic?:R | ambiguous | none  (see the report legend)."""
    strong = [h for h in hyps if h[3] >= DETECTION_DB]
    if not strong:
        return "none"
    if any(h[0] == declared for h in strong):
        return "declared"
    best = strong[0]
    rates = {h[0] for h in strong if h[3] >= best[3] - 6.0}
    if len(rates) > 1:
        return "ambiguous"
    ratio = declared / best[0]
    if ratio >= 2 and abs(ratio - round(ratio)) < 1e-9:
        return f"harmonic?:{best[0]:g}"
    return f"other:{best[0]:g}"


# ---- report ---------------------------------------------------------------------------------
def _cell(n: int) -> str:
    return "0" if n == 0 else (f"<{MIN_CELL}" if n < MIN_CELL else str(n))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--per-rate", type=int, default=25)
    ap.add_argument("--seconds", type=float, default=60.0, help="signal length read from the middle of each file")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)

    files = sorted(args.folder.rglob("*.edf"))
    by_rate: dict[float, list[Path]] = defaultdict(list)
    n_unreadable = n_mixed = 0
    sidecar: dict[float, Counter] = defaultdict(Counter)
    for p in files:
        try:
            edf = Edf(p)
            idx = scalp_channels(edf.labels)
            if not idx:
                n_unreadable += 1
                continue
            rates = {edf.rate(i) for i in idx}
            if len(rates) != 1:
                n_mixed += 1
                continue
            rate = rates.pop()
            by_rate[rate].append(p)
            js = p.with_suffix(".json")
            if js.exists():
                ch = json.loads(js.read_text(encoding="utf-8")).get("channels", [])
                names = scalp_channels([str(c.get("label", "")) for c in ch])
                jr = {float(ch[i]["sampling_rate_hz"]) for i in names}
                sidecar[rate]["agrees" if jr == {rate} else "differs"] += 1
        except (EdfError, OSError, ValueError, KeyError):
            n_unreadable += 1

    rng = random.Random(args.seed)
    peaks: dict[float, Counter] = {}
    print(f"EDF files found: {len(files)}  (unreadable or without scalp channels: {n_unreadable}; "
          f"mixed scalp rates inside one file: {n_mixed})")  # fmt: skip
    print("\nDeclared scalp rate (header) -> sidecar agreement")
    for rate in sorted(by_rate):
        c = sidecar[rate]
        print(f"  {rate:>7g} Hz  files={_cell(len(by_rate[rate])):>5}  "
              f"sidecar agrees={_cell(c['agrees']):>5}  differs={_cell(c['differs']):>5}")  # fmt: skip

    print(f"\nMains-line position check, up to {args.per_rate} sampled files per declared rate")
    print("  declared    = a line sits where the declared rate puts 50/60 Hz")
    print("  other:R     = no such line, but one where true rate R would put it")
    print("  harmonic?:R = as other:R, but declared/R is a whole number, so it may just be the 2nd/4th")
    print("                mains harmonic of the declared rate with the 50/60 Hz fundamental filtered out")
    print("  ambiguous   = several unrelated rates fit equally well")
    print("  none        = no line found (notch filtered); the check says nothing about those files")
    for rate in sorted(by_rate):
        sample = rng.sample(by_rate[rate], min(args.per_rate, len(by_rate[rate])))
        tally: Counter[str] = Counter()
        peaks[rate] = Counter()
        for p in sample:
            edf = Edf(p)
            i = min(scalp_channels(edf.labels))
            mid = max(edf.duration_s / 2 - args.seconds / 2, 0.0)
            spec = psd(edf.read(i, mid, mid + args.seconds), rate)
            tally[verdict(hypotheses_from_psd(*spec, rate), rate) if spec else "none"] += 1
            pk = top_peak(*spec, rate) if spec else None
            peaks[rate]["no peak" if pk is None else f"{pk:.0f} Hz"] += 1
        row = "  ".join(f"{k}={_cell(v)}" for k, v in sorted(tally.items()))
        print(f"  {rate:>7g} Hz  n={len(sample):>3}  {row}")

    print("\nStrongest narrow-band peak per sampled file (20 Hz to 90% of Nyquist, declared time base).")
    print(f"Only frequencies seen in >= {MIN_CELL} files are listed; the rest are pooled.")
    for rate in sorted(peaks):
        c = peaks[rate]
        common = [(k, v) for k, v in c.most_common() if v >= MIN_CELL and k != "no peak"]
        rest = sum(v for k, v in c.items() if k != "no peak") - sum(v for _, v in common)
        txt = "  ".join(f"{k}={v}" for k, v in common[:6])
        print(f"  {rate:>7g} Hz  {txt}  | other peak frequencies={_cell(rest)}  no peak={_cell(c['no peak'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
