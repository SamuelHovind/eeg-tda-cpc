#!/usr/bin/env python3
"""How much of the day 1-2 EEG is suppressed?  Counts only, strictly read-only.

SINGLE FILE, no repo and no install needed: copy just this file next to your data and run it.
Requires Python 3.9+, numpy and scipy (no pandas, no mne).

It reads the metadata table (manifest.csv) and the EDF files it points to (header and the 19 scalp channels). It writes
nothing: output goes to the screen only and the code contains no write, delete, rename or create
call (a test checks this). Printed as COUNTS ONLY: cells under 5 are shown as "<5"; no patient
keys, file names or dates. Totals are printed too, so a hidden cell can sometimes be inferred by
subtraction between tables.

The rules are the pipeline's Stage 2 rules (src/eegtda/windows/background.py and the
`preprocessing`/`windows` sections of configs/default.yaml), so the counts match what the pipeline
will do:
  - recordings on --days (default 1,2) with all 19 scalp channels; legacy names T3/T4/T5/T6 and a
    trailing "-Ref" are mapped; later copies with the same patient, day, header start time, length
    and labels are skipped as duplicates
  - microvolts, 0.5-45 Hz band-pass (4th-order Butterworth, zero phase) and 50 + 60 Hz notches at
    the native rate, then the --reference (average, the proposed setting, or laplacian)
  - non-overlapping --window-s windows (default 60 s); a window is invalid if a channel is flat
    (std < 0.1 uV) or exceeds 500 uV anywhere
  - suppression: a stretch of >= 0.5 s in which the peak-to-peak amplitude over 0.25 s is below
    10 uV. Class by the suppressed share of the window: < 0.1 continuous, >= 0.1 discontinuous,
    >= 0.5 with >= 2 bursts burst_suppression, >= 0.9 suppressed
"Below 10 uV" is judged three ways, side by side: in ALL channels ("all", the pipeline's current
Stage 2 rule), in 75 % of channels ("75pct") and in the median channel ("median"). The all-channel
rule misses suppression when ECG or a few noisy electrodes break every stretch (with ECG on a few channels at a heart rate
of 110/min, an isoelectric EEG comes out "continuous"); the median-channel rule would call activity
in fewer than half of the channels suppressed. The amplitude table (median-channel RMS) tells the
two situations apart. The classes are automated and unreviewed.

By default only outcome-free tables are printed. --with-cpc --rule <all|75pct|median> adds the
grouped CPC (1-2 / 3 / 4-5) split of the candidate subsets for that one rule: fix the rule and the
subset definition from the outcome-free tables first.

Usage:
    python suppression_counts.py <manifest.csv or its folder> [--days 1,2] [--minutes 8,16]
        [--window-s 60] [--reference average|laplacian] [--limit N] [--with-cpc --rule median]
        [--col patient=patient_key ...]
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    import numpy as np
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos
except ImportError:  # pragma: no cover
    sys.exit("This script needs numpy and scipy:  python -m pip install numpy scipy")

CHANNELS = "Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2".split()
ALIASES = {"t3": "t7", "t4": "t8", "t5": "p7", "t6": "p8"}
NEIGHBOURS = {
    "Fp1": ("Fp2", "F7", "F3"), "Fp2": ("Fp1", "F4", "F8"),
    "F7": ("Fp1", "F3", "T7"), "F3": ("Fp1", "F7", "Fz", "C3"), "Fz": ("F3", "F4", "Cz"),
    "F4": ("Fp2", "Fz", "F8", "C4"), "F8": ("Fp2", "F4", "T8"),
    "T7": ("F7", "C3", "P7"), "C3": ("F3", "T7", "Cz", "P3"), "Cz": ("Fz", "C3", "C4", "Pz"),
    "C4": ("F4", "Cz", "T8", "P4"), "T8": ("F8", "C4", "P8"),
    "P7": ("T7", "P3", "O1"), "P3": ("C3", "P7", "Pz", "O1"), "Pz": ("Cz", "P3", "P4"),
    "P4": ("C4", "Pz", "P8", "O2"), "P8": ("T8", "P4", "O2"),
    "O1": ("P7", "P3", "O2"), "O2": ("P8", "P4", "O1"),
}  # fmt: skip
UNIT_TO_UV = {"uv": 1.0, "µv": 1.0, "μv": 1.0, "mv": 1e3, "v": 1e6}
DEFAULT_COLUMNS = {
    "patient": "patient_key", "edf": "edf_file", "day": "days_from_arrest", "cpc": "cpc_discharge",
}  # fmt: skip
# configs/default.yaml (preprocessing, windows.artifact, windows.background)
BANDPASS_HZ, NOTCH_HZ, NOTCH_Q = (0.5, 45.0), (50.0, 60.0), 35.0
FLAT_UV, EXTREME_UV = 0.1, 500.0
SUPP_UV, SUPP_MIN_S, LOCAL_S, BURST_MIN_S = 10.0, 0.5, 0.25, 0.1
DISCONT_MIN, BS_MIN, BS_MIN_BURSTS, SUPPRESSED_MIN = 0.1, 0.5, 2, 0.9
CLASSES = ("continuous", "discontinuous", "burst_suppression", "suppressed")
RULES = {
    "all": 100.0,
    "75pct": 75.0,
    "median": 50.0,
}  # percentile over channels of the peak-to-peak
AMP_CUTS_UV = (2.5, 5.0, 10.0)  # median-channel RMS; ~2.5 uV RMS is ~10 uV peak-to-peak
CPC_PATTERN = re.compile(r"(?i)^\s*(?:cpc\s*)?([1-5])(?:\.0+)?\s*$")
CPC_GROUP = {1: "CPC 1-2", 2: "CPC 1-2", 3: "CPC 3", 4: "CPC 4-5", 5: "CPC 4-5"}
MIN_CELL, PAD_S, CHUNK_WINDOWS = 5, 10.0, 10
TABLE_NAMES = ("manifest.csv", "metadata.csv")  # looked for, in this order, when given a folder
QUANTILES = (10, 25, 50, 75, 90)


class SkipRecording(ValueError):
    pass


def cell(n: int) -> str:
    return "<5" if 0 < n < MIN_CELL else str(n)


def _key(label: str) -> str:
    k = label.strip().casefold()
    k = k[:-4] if k.endswith("-ref") else k
    return ALIASES.get(k, k)


# ---- EDF header and samples (same arithmetic as src/eegtda/preprocessing/edf.py) ---------------
class Edf:
    def __init__(self, path: Path) -> None:
        self.path = path
        with open(path, "rb") as fh:
            fixed = fh.read(256)
            ns = int(float(fixed[252:256].decode("ascii", "replace")))
            ext = fh.read(256 * ns)
        if len(fixed) < 256 or ns < 1 or len(ext) < 256 * ns:
            raise SkipRecording("unreadable EDF header")
        if fixed[192:236].decode("ascii", "replace").strip().startswith("EDF+D"):
            raise SkipRecording("discontinuous EDF+D")
        self.header_bytes = int(float(fixed[184:192].decode("ascii", "replace")))
        self.record_s = float(fixed[244:252].decode("ascii", "replace"))
        self.start_time = fixed[176:184].decode("ascii", "replace").strip()
        widths = [16, 80, 8, 8, 8, 8, 8, 80, 8, 32]
        cols, acc = [], 0
        for w in widths:
            cols.append([ext[acc + i * w : acc + (i + 1) * w].decode("ascii", "replace").strip()
                         for i in range(ns)])  # fmt: skip
            acc += w * ns
        self.labels, self.dims = cols[0], cols[2]
        self.pmin, self.pmax, self.dmin, self.dmax = (
            [float(v) for v in cols[k]] for k in (3, 4, 5, 6)
        )
        self.n_per = [int(float(v)) for v in cols[8]]
        self.offsets = np.concatenate([[0], np.cumsum(self.n_per)[:-1]]).astype(int).tolist()
        self.record_samples = int(sum(self.n_per))
        declared = int(float(fixed[236:244].decode("ascii", "replace")))
        available = (path.stat().st_size - self.header_bytes) // (2 * self.record_samples)
        self.n_records = available if declared < 0 else min(declared, available)
        if self.record_s <= 0 or self.n_records <= 0:
            raise SkipRecording("empty EDF")

    def read(self, i: int, start: int, stop: int) -> np.ndarray:
        n = self.n_per[i]
        start, stop = max(start, 0), min(stop, self.n_records * n)
        r0, r1 = start // n, -(-stop // n)
        mm = np.memmap(self.path, dtype="<i2", mode="r", offset=self.header_bytes,
                       shape=(self.n_records, self.record_samples))  # fmt: skip
        x = (
            np.asarray(mm[r0:r1, self.offsets[i] : self.offsets[i] + n])
            .reshape(-1)
            .astype(np.float64)
        )
        del mm
        x = x[start - r0 * n : stop - r0 * n]
        gain = (
            (self.pmax[i] - self.pmin[i]) / (self.dmax[i] - self.dmin[i])
            if self.dmax[i] != self.dmin[i]
            else 1.0
        )
        return (x - self.dmin[i]) * gain + self.pmin[i]


def scalp(edf: Edf) -> tuple[list[int], list[float], float]:
    """Indices of the 19 channels in CHANNELS order, their uV scale and the common rate."""
    found: dict[str, int] = {}
    wanted = {c.casefold(): c for c in CHANNELS}
    for i, lab in enumerate(edf.labels):
        c = wanted.get(_key(lab))
        if c is not None:
            if c in found:
                raise SkipRecording("duplicated scalp channel")
            found[c] = i
    if len(found) != len(CHANNELS):
        raise SkipRecording("incomplete layout")
    idx = [found[c] for c in CHANNELS]
    scale = [UNIT_TO_UV.get(edf.dims[i].strip().casefold(), math.nan) for i in idx]
    if any(s != s for s in scale):
        raise SkipRecording("unknown unit")
    rates = {edf.n_per[i] / edf.record_s for i in idx}
    if len(rates) != 1:
        raise SkipRecording("mixed scalp sampling rates")
    return idx, scale, rates.pop()


# ---- Stage 2 rules ------------------------------------------------------------------------------
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _ptp(w: np.ndarray, fs: float) -> np.ndarray:
    span = max(int(round(LOCAL_S * fs)), 2)
    return maximum_filter1d(w, span, axis=1, mode="nearest") - minimum_filter1d(
        w, span, axis=1, mode="nearest"
    )


def background(w: np.ndarray, fs: float, pct: float = 100.0, ptp=None) -> tuple[str, float]:
    """Stage 2 class and suppressed share; `pct` = channel percentile that must be below 10 uV
    (100 = every channel, the pipeline's current rule)."""
    ptp = _ptp(w, fs) if ptp is None else ptp
    level = ptp.max(axis=0) if pct >= 100 else np.percentile(ptp, pct, axis=0)
    need = int(round(SUPP_MIN_S * fs))
    segs = [(a, b) for a, b in _runs(level < SUPP_UV) if b - a >= need]
    frac = sum(b - a for a, b in segs) / w.shape[1]
    active = np.ones(w.shape[1], dtype=bool)
    for a, b in segs:
        active[a:b] = False
    ends, starts = {b for _, b in segs}, {a for a, _ in segs}
    bursts = sum(
        1
        for a, b in _runs(active)
        if b - a >= int(round(BURST_MIN_S * fs)) and (a in ends or b in starts)
    )
    if frac >= SUPPRESSED_MIN:
        return "suppressed", frac
    if frac >= BS_MIN and bursts >= BS_MIN_BURSTS:
        return "burst_suppression", frac
    return ("discontinuous" if frac >= DISCONT_MIN else "continuous"), frac


def reference(x: np.ndarray, scheme: str) -> np.ndarray:
    if scheme == "average":
        return x - x.mean(axis=0, keepdims=True)
    pos = {c: i for i, c in enumerate(CHANNELS)}
    return np.stack([x[pos[c]] - x[[pos[n] for n in NEIGHBOURS[c]]].mean(axis=0) for c in CHANNELS])


def filters(fs: float) -> list[np.ndarray]:
    sos = [butter(4, list(BANDPASS_HZ), btype="bandpass", fs=fs, output="sos")]
    sos += [tf2sos(*iirnotch(f0, NOTCH_Q, fs=fs)) for f0 in NOTCH_HZ if f0 < fs / 2]
    return sos


def windows_of(edf: Edf, window_s: float, scheme: str):
    """Yield one dict per window: valid, reason, cls and frac per rule, median-channel RMS."""
    idx, scale, fs = scalp(edf)
    n_win = int(edf.n_records * edf.record_s // window_s)
    if n_win == 0:
        raise SkipRecording("shorter than one window")
    sos, wn, pad = filters(fs), int(round(window_s * fs)), int(round(PAD_S * fs))
    for c0 in range(0, n_win, CHUNK_WINDOWS):
        c1 = min(c0 + CHUNK_WINDOWS, n_win)
        a, b = c0 * wn, c1 * wn
        lo = max(a - pad, 0)
        x = np.stack([edf.read(i, lo, b + pad) * s for i, s in zip(idx, scale)])
        for f in sos:
            x = sosfiltfilt(f, x, axis=1)
        x = reference(x[:, a - lo : a - lo + (b - a)], scheme)
        for k in range(c1 - c0):
            w = x[:, k * wn : (k + 1) * wn]
            if (w.std(axis=1) < FLAT_UV).any():
                yield {"valid": False, "reason": "flat channel"}
            elif (np.abs(w) > EXTREME_UV).any():
                yield {"valid": False, "reason": "> 500 uV"}
            else:
                ptp = _ptp(w, fs)
                res = {r: background(w, fs, pct, ptp) for r, pct in RULES.items()}
                amp = float(np.median(np.sqrt((w**2).mean(axis=1))))
                yield {"valid": True, "reason": "", "cls": {r: v[0] for r, v in res.items()},
                       "frac": {r: v[1] for r, v in res.items()}, "amp": amp}  # fmt: skip


# ---- cohort -------------------------------------------------------------------------------------
def analyse(csv_path: Path, columns: dict[str, str], days: set[int], window_s: float, scheme: str,
            with_cpc: bool, limit: int | None = None):  # fmt: skip
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        need = [columns[c] for c in ("patient", "edf", "day") + (("cpc",) if with_cpc else ())]
        absent = [h for h in need if h not in header]
        if absent:
            raise SystemExit(f"column header(s) not found in {csv_path.name}: {absent}")
        rows = list(reader)
    flow: Counter[str] = Counter()
    win: dict[str, list] = defaultdict(list)  # patient -> [window dicts]
    cpc_vals: dict[str, set[int]] = defaultdict(set)
    seen: set[tuple] = set()
    index: dict[str, Path] | None = None
    root = csv_path.parent
    done = 0
    for r in rows:
        pid = (r.get(columns["patient"]) or "").strip()
        try:
            day = int(float(r.get(columns["day"]) or "nan"))
        except ValueError:
            day = -1
        if not pid or day not in days:
            continue
        if with_cpc:
            m = CPC_PATTERN.match(r.get(columns["cpc"]) or "")
            if m:
                cpc_vals[pid].add(int(m.group(1)))
        if limit is not None and done >= limit:
            break
        flow["recordings on the chosen days"] += 1
        rel = Path((r.get(columns["edf"]) or "").strip())
        path = rel if rel.is_absolute() else root / rel
        if not path.is_file():
            if index is None:
                index = {f.name: f for f in root.rglob("*") if f.suffix.casefold() == ".edf"}
            path = index.get(rel.name, path)
        if not path.is_file():
            flow["skipped: EDF not found"] += 1
            continue
        try:
            edf = Edf(path)
            key = (pid, day, edf.start_time, edf.n_records, edf.record_s, tuple(edf.labels))
            if key in seen:
                raise SkipRecording("duplicate copy")
            seen.add(key)
            rec = [dict(w, day=day) for w in windows_of(edf, window_s, scheme)]
        except SkipRecording as exc:
            flow[f"skipped: {exc}"] += 1
            continue
        except (OSError, ValueError, IndexError):
            flow["skipped: unreadable EDF"] += 1
            continue
        win[pid].extend(rec)
        flow["recordings analysed"] += 1
        if sum(not w["valid"] for w in rec) > len(rec) / 2:
            flow["analysed, but > 50 % of windows invalid"] += 1
        done += 1
        if done % 25 == 0:
            print(f"... {done} recordings read", file=sys.stderr)
    cpc = {
        p: CPC_GROUP[next(iter(v))] if len(v) == 1 else "CPC missing" for p, v in cpc_vals.items()
    }
    return flow, win, cpc


def subsets(
    win: dict[str, list], window_s: float, minutes: list[float], rule: str
) -> dict[str, set[str]]:
    """Candidate definitions of the 'non-suppressed' analysis population under one channel rule."""
    out: dict[str, set[str]] = defaultdict(set)
    for pid, ws in win.items():
        valid = [w for w in ws if w["valid"]]
        if not valid:
            continue
        n = Counter(w["cls"][rule] for w in valid)
        cont, cd = n["continuous"], n["continuous"] + n["discontinuous"]
        for m in minutes:
            k = int(math.ceil(m * 60 / window_s))
            tag = f">= {m:g} min"
            if len(valid) >= k:
                out[f"{tag} valid (any class)"].add(pid)
            if cont >= k:
                out[f"{tag} continuous"].add(pid)
            if cd >= k:
                out[f"{tag} continuous or discontinuous"].add(pid)
            if len(valid) >= k and cont / len(valid) >= 0.5:
                out[f"{tag} valid, majority continuous"].add(pid)
    return out


def _row(name: str, values, width: int = 10, label: int = 34) -> str:
    return f"  {name:<{label}}" + "".join(
        f"{v if isinstance(v, str) else cell(v):>{width}}" for v in values
    )


def report(flow, win, cpc, window_s: float, minutes: list[float], cpc_rule, settings: str) -> None:
    print(f"Settings: {settings}\n")
    print("Recordings")
    order = ["recordings on the chosen days"] + sorted(k for k in flow if k.startswith("skipped"))
    for k in order + ["recordings analysed", "analysed, but > 50 % of windows invalid"]:
        print(_row(k, [flow[k]], 7, 45))
    pats = sorted(p for p, ws in win.items() if any(w["valid"] for w in ws))
    print(_row("patients with >= 1 valid window", [len(pats)], 7, 45))

    days = sorted({w["day"] for ws in win.values() for w in ws})
    allw = [w for ws in win.values() for w in ws]
    print(f"\nWindows ({window_s:g} s)")
    print(_row("", ["all", *[f"day {d}" for d in days]]))
    for reason in ("flat channel", "> 500 uV"):
        sel = [w for w in allw if not w["valid"] and w["reason"] == reason]
        print(
            _row(f"invalid: {reason}", [len(sel), *[sum(w["day"] == d for w in sel) for d in days]])
        )
    for rule in RULES:
        print(
            f"  below 10 uV in {rule} channel(s):"
            if rule == "all"
            else f"  below 10 uV in the {rule} channel:"
        )
        for c in CLASSES:
            sel = [w for w in allw if w["valid"] and w["cls"][rule] == c]
            print(_row(f"  {c}", [len(sel), *[sum(w["day"] == d for w in sel) for d in days]]))

    amp = {p: float(np.median([w["amp"] for w in win[p] if w["valid"]])) for p in pats}
    print("\nAmplitude: patient median of the median-channel RMS (uV)")
    if len(pats) >= MIN_CELL:
        q = np.percentile(list(amp.values()), QUANTILES)
        print("  " + "  ".join(f"p{p}={v:.1f}" for p, v in zip(QUANTILES, q)))
    for cut in AMP_CUTS_UV:
        print(_row(f"patients below {cut:g} uV RMS", [sum(v < cut for v in amp.values())], 7, 45))

    bands = (
        [(0.0, AMP_CUTS_UV[0])]
        + list(zip(AMP_CUTS_UV, AMP_CUTS_UV[1:]))
        + [(AMP_CUTS_UV[-1], math.inf)]
    )
    band_of = {p: next(f"{lo:g}-{hi:g} uV" if hi < math.inf else f">= {lo:g} uV" for lo, hi in bands
                       if lo <= amp[p] < hi) for p in pats}  # fmt: skip
    print(
        "\nAmplitude band x most frequent class, per rule (patients): a rule that suits this data"
    )
    print(
        "calls the lowest-amplitude patients suppressed or burst-suppressed, and few of the others"
    )
    for r in RULES:
        print(_row(f"rule '{r}'", [c[:10] for c in CLASSES], 12, 20))
        for lo, hi in bands:
            name = f"{lo:g}-{hi:g} uV" if hi < math.inf else f">= {lo:g} uV"
            members = [p for p in pats if band_of[p] == name]
            n = Counter()
            for p in members:
                k = Counter(w["cls"][r] for w in win[p] if w["valid"])
                n[max(CLASSES, key=lambda c: (k[c], -CLASSES.index(c)))] += 1
            print(_row(f"  {name}", [n[c] for c in CLASSES], 12, 20))

    print("\nPatients by their most frequent class (valid windows)")
    print(_row("", list(RULES)))
    dom = {r: Counter() for r in RULES}
    for p in pats:
        for r in RULES:
            n = Counter(w["cls"][r] for w in win[p] if w["valid"])
            dom[r][max(CLASSES, key=lambda c: (n[c], -CLASSES.index(c)))] += 1
    for c in CLASSES:
        print(_row(c, [dom[r][c] for r in RULES]))

    print("\nPer patient (valid windows)")
    if len(pats) >= MIN_CELL:
        for r in RULES:
            v = [float(np.mean([w["frac"][r] for w in win[p] if w["valid"]])) for p in pats]
            q = np.percentile(v, QUANTILES)
            print(
                f"  {'suppressed share, ' + r + ' rule':<34}"
                + "  ".join(f"p{p}={x:.2f}" for p, x in zip(QUANTILES, q))
            )
        v = [sum(w["valid"] for w in win[p]) * window_s / 60 for p in pats]
        q = np.percentile(v, QUANTILES)
        print(f"  {'valid minutes':<34}" + "  ".join(f"p{p}={x:.1f}" for p, x in zip(QUANTILES, q)))

    subs = {r: subsets(win, window_s, minutes, r) for r in RULES}
    names = sorted({n for d in subs.values() for n in d}, key=lambda s: (float(s.split()[1]), s))
    print("\nCandidate analysis populations (patients)")
    print(_row("", list(RULES), label=40))
    for n in names:
        print(_row(n, [len(subs[r].get(n, ())) for r in RULES], label=40))
    if cpc_rule:
        groups = ("CPC 1-2", "CPC 3", "CPC 4-5", "CPC missing")
        print(f"\n  OUTCOME-LINKED, rule '{cpc_rule}': the rule and subset must already be fixed.")
        print(_row("", ["all", *groups], 13, 40))
        for n in names:
            members = subs[cpc_rule].get(n, set())
            print(
                _row(
                    n,
                    [
                        len(members),
                        *[sum(cpc.get(p, "CPC missing") == g for p in members) for g in groups],
                    ],
                    13,
                    40,
                )
            )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "path",
        type=Path,
        help=f"the metadata table, or the folder that holds {' or '.join(TABLE_NAMES)}",
    )
    ap.add_argument("--days", default="1,2", help="days_from_arrest values to include")
    ap.add_argument(
        "--minutes", default="8,16", help="minute thresholds for the candidate populations"
    )
    ap.add_argument("--window-s", type=float, default=60.0)
    ap.add_argument("--reference", choices=("average", "laplacian"), default="average")
    ap.add_argument(
        "--limit", type=int, default=None, help="read only the first N recordings (a quick check)"
    )
    ap.add_argument(
        "--with-cpc", action="store_true", help="add the grouped CPC split (outcome-linked)"
    )
    ap.add_argument("--rule", choices=tuple(RULES), help="the one channel rule the CPC split uses")
    ap.add_argument("--col", action="append", default=[], metavar="NAME=HEADER",
                    help=f"column header override; names: {', '.join(DEFAULT_COLUMNS)}")  # fmt: skip
    a = ap.parse_args(argv)
    if a.with_cpc and not a.rule:
        ap.error("--with-cpc needs --rule (all, 75pct or median), fixed beforehand")
    columns = dict(DEFAULT_COLUMNS)
    for item in a.col:
        name, _, head = item.partition("=")
        if name not in columns or not head:
            ap.error(f"--col expects NAME=HEADER with NAME in {list(columns)}")
        columns[name] = head
    csv_path = a.path
    if a.path.is_dir():
        csv_path = next(
            (a.path / n for n in TABLE_NAMES if (a.path / n).is_file()), a.path / TABLE_NAMES[0]
        )
    if not csv_path.is_file():
        ap.error(f"metadata table not found (looked for {' or '.join(TABLE_NAMES)})")
    days = {int(d) for d in a.days.split(",")}
    minutes = [float(m) for m in a.minutes.split(",")]
    flow, win, cpc = analyse(csv_path, columns, days, a.window_s, a.reference, a.with_cpc, a.limit)
    settings = (f"days {sorted(days)}, {a.window_s:g} s windows, {a.reference} reference, "
                f"suppression < {SUPP_UV:g} uV for >= {SUPP_MIN_S:g} s"
                + (f", first {a.limit} recordings only" if a.limit else ""))  # fmt: skip
    report(flow, win, cpc, a.window_s, minutes, a.rule if a.with_cpc else None, settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
