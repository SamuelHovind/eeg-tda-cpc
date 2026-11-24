#!/usr/bin/env python3
"""How much full-layout EEG is there per patient and day?  Counts only, strictly read-only.

SINGLE FILE, no repo and no install needed: copy just this file next to your data and run it.
Requires Python 3.9+ and numpy (no pandas, scipy, mne).

It reads metadata.csv and the small JSON sidecars it points to, nothing else (the EDF files are
never opened). It writes nothing: output goes to the screen only, there is no output-file option,
and the code contains no write, delete, rename or create call (a test checks this).

Only recordings with all 19 scalp channels count ("complete"); the rest are tallied separately.
"Minutes" are recorded minutes taken from the sidecar (sample count / rate of the scalp channels),
so they are an UPPER bound on usable minutes: artifact removal comes on top.

Printed as COUNTS ONLY: cells under 5 are shown as "<5"; no patient keys, file names or dates.
(Totals are printed too, so a small cell can be inferred by subtraction in the older tables; in the
long-monitoring section a lone hidden cell hides the next-smallest cell of its column as well,
shown as "*".)

By default only the outcome-free tables are printed. The tables split by CPC come with --with-cpc.
Read the outcome-free tables first, fix the minimum-coverage rule from them, and only then ask
for the CPC tables, so the rule is not tuned on outcome.

days_from_arrest counts calendar days (day 0 = the arrest date), so the 24-48 h epoch after arrest
lies inside day 1 + day 2; "1-2" is the natural span for it.

Usage:
    python coverage_counts.py <metadata.csv or its folder> [--with-cpc]
        [--spans 0,1,2,3,4,5+,1-2,1-3,0-3,all] [--thresholds 5,10,30,60,150,300]
        [--long-min 150] [--col patient=patient_key ...]

The long-monitoring section compares patients with >= --long-min complete-layout minutes in total
(all days) against everyone else: recordings, hours, spread over days, sampling rate, layout, sex,
and (only with --with-cpc) CPC.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover
    sys.exit("This script needs numpy:  python -m pip install numpy")

CANONICAL = (
    "Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2".split()  # fmt: skip
)
CANONICAL_KEYS = {c.casefold() for c in CANONICAL}
ALIASES = {"t3": "t7", "t4": "t8", "t5": "p7", "t6": "p8"}  # old -> modern 10-20 names
DEFAULT_COLUMNS = {
    "patient": "patient_key",
    "json": "json_file",
    "day": "days_from_arrest",
    "cpc": "cpc_discharge",
    "recording_duration": "recording_duration_seconds",
    "edf_duration": "adf_duration_seconds",
    "sex": "sex",
}
OPTIONAL = ("recording_duration", "edf_duration", "sex")
ANNOTATION_LABELS = {"edf annotations"}
MIN_CELL = 5
CPC_PATTERN = re.compile(r"(?i)^\s*(?:cpc\s*)?([1-5])(?:\.0+)?\s*$")
QUANTILES = (10, 25, 50, 75, 90)
SEX_MAP = {"f": "F", "female": "F", "kvinne": "F", "k": "F", "m": "M", "male": "M", "mann": "M"}
RATE_CLASSES = (256.0, 500.0, 512.0, 1000.0, 1024.0, 2000.0, 2048.0)
RATIO_BINS = (0.0, 0.9, 0.99, 1.01, 1.1, math.inf)


class CoverageError(ValueError):
    pass


def cell(n: int) -> str:
    return "0" if n == 0 else (f"<{MIN_CELL}" if n < MIN_CELL else str(n))


def _key(label: str) -> str:
    k = label.strip().casefold()
    return k[:-4] if k.endswith("-ref") else k


def scalp_indices(labels: list[str]) -> dict[int, str] | None:
    """index -> canonical lower-case name; None if two labels map to the same channel."""
    out: dict[int, str] = {}
    seen: set[str] = set()
    for i, lab in enumerate(labels):
        k = ALIASES.get(_key(lab), _key(lab))
        if k in CANONICAL_KEYS:
            if k in seen:
                return None
            out[i] = k
            seen.add(k)
    return out


def number(value: str | None) -> float:
    try:
        return float(str(value).strip())
    except ValueError:
        return math.nan


# ---- reading ------------------------------------------------------------------------------------
class Rec:
    __slots__ = (
        "patient",
        "day",
        "complete",
        "minutes",
        "signature",
        "rec_dur_s",
        "edf_dur_s",
        "sidecar",
        "rate",
        "n_scalp",
        "sex",
    )

    def __init__(self, patient: str, day: int | None, rec_dur_s: float, edf_dur_s: float) -> None:
        self.patient = patient
        self.day = day
        self.complete = False
        self.minutes = math.nan
        self.signature: tuple = ()
        self.rec_dur_s = rec_dur_s
        self.edf_dur_s = edf_dur_s
        self.sidecar = "ok"  # ok | missing | unreadable
        self.rate = math.nan  # sampling rate of the scalp channels (nan if mixed or unknown)
        self.n_scalp = 0
        self.sex = ""  # F | M | "" (unknown)


def read_sidecar(path: Path) -> tuple[bool, float, tuple, float, int]:
    """(complete layout, minutes on the scalp channels, layout+sample-count signature, scalp rate, n scalp)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    channels = data.get("channels") if isinstance(data, dict) else None
    if not isinstance(channels, list) or not channels:
        raise CoverageError("no channels")
    channels = [
        c for c in channels if str(c.get("label", "")).strip().casefold() not in ANNOTATION_LABELS
    ]
    idx = scalp_indices([str(c.get("label", "")) for c in channels])
    complete = idx is not None and len(idx) == len(CANONICAL)
    minutes = math.nan
    signature: tuple = ()
    rate = math.nan
    if idx:
        rates = {number(channels[i].get("sampling_rate_hz")) for i in idx}
        rate = rates.pop() if len(rates) == 1 else math.nan
        durs = []
        for i in idx:
            n, fs = (
                number(channels[i].get("sample_count")),
                number(channels[i].get("sampling_rate_hz")),
            )
            if fs > 0 and n == n:
                durs.append(n / fs)
        if durs:
            minutes = max(durs) / 60.0
        signature = tuple(sorted((idx[i], number(channels[i].get("sample_count"))) for i in idx))
    return complete, minutes, signature, rate, len(idx) if idx else 0


def load(csv_path: Path, columns: dict[str, str], with_cpc: bool):
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        required = [c for c in columns if c not in OPTIONAL and (c != "cpc" or with_cpc)]
        absent = [columns[c] for c in required if columns[c] not in header]
        if absent:
            raise CoverageError(f"column header(s) not found in metadata.csv: {absent}")
        raw = list(reader)
    counts: Counter[str] = Counter()
    counts["rows"] = len(raw)
    seen: set[tuple] = set()
    rows = []
    for r in raw:
        key = tuple(r.items())
        if key in seen:
            counts["exact duplicate rows dropped"] += 1
            continue
        seen.add(key)
        rows.append(r)

    root = csv_path.parent
    index: dict[str, Path] | None = None
    recs: list[Rec] = []
    cpc_by_patient: dict[str, set[int]] = defaultdict(set)
    for r in rows:
        pid = (r.get(columns["patient"]) or "").strip()
        if not pid:
            counts["rows without patient key (skipped)"] += 1
            continue
        d = number(r.get(columns["day"]))
        day = int(d) if d == d and d == int(d) and d >= 0 else None
        rec = Rec(
            pid,
            day,
            number(r.get(columns["recording_duration"]))
            if columns["recording_duration"] in header
            else math.nan,
            number(r.get(columns["edf_duration"]))
            if columns["edf_duration"] in header
            else math.nan,
        )
        if columns["sex"] in header:
            rec.sex = SEX_MAP.get((r.get(columns["sex"]) or "").strip().casefold(), "")
        if with_cpc:
            m = CPC_PATTERN.match(r.get(columns["cpc"]) or "")
            if m:
                cpc_by_patient[pid].add(int(m.group(1)))
        js = Path((r.get(columns["json"]) or "").strip())
        path = js if js.is_absolute() else root / js
        if not path.is_file():
            if index is None:
                index = {f.name: f for f in root.rglob("*.json")}
            path = index.get(js.name, path)
        if not path.is_file():
            rec.sidecar = "missing"
        else:
            try:
                (rec.complete, rec.minutes, rec.signature, rec.rate, rec.n_scalp) = read_sidecar(
                    path
                )
            except (CoverageError, ValueError, OSError, AttributeError, TypeError):
                rec.sidecar = "unreadable"
        recs.append(rec)

    cpc: dict[str, int | None] = {}
    for pid in {r.patient for r in recs}:
        vals = cpc_by_patient.get(pid, set())
        if len(vals) > 1:
            counts["patients with conflicting CPC (treated as missing)"] += 1
        cpc[pid] = next(iter(vals)) if len(vals) == 1 else None
    return recs, cpc, counts


# ---- spans --------------------------------------------------------------------------------------
def parse_span(token: str) -> tuple[str, int, float]:
    t = token.strip()
    if t == "all":
        return "all days", 0, math.inf
    if t.endswith("+"):
        return f"day {t}", int(t[:-1]), math.inf
    if "-" in t:
        a, b = t.split("-")
        return f"days {a}-{b}", int(a), float(int(b))
    return f"day {t}", int(t), float(int(t))


def in_span(day: int | None, lo: int, hi: float) -> bool:
    return day is not None and lo <= day <= hi


# ---- tables -------------------------------------------------------------------------------------
def quantile_cells(values: list[float]) -> list[str]:
    if len(values) < MIN_CELL:
        return ["<5"] * len(QUANTILES) if values else ["-"] * len(QUANTILES)
    return [f"{np.percentile(values, q):.0f}" for q in QUANTILES]


def coverage_table(
    title: str,
    by_patient: dict[str, list[Rec]],
    spans: list[tuple[str, int, float]],
    thresholds: list[float],
    drop_possible_duplicates: set[int] | None = None,
) -> None:
    """Per span: patients with complete-layout data, quantiles of their minutes, and how many reach
    each threshold; the same for the longest single recording and the number of recordings."""
    print(f"\n{title}")
    head_q = " ".join(f"p{q:<3}" for q in QUANTILES)
    head_t = " ".join(f">={t:g}".rjust(6) for t in thresholds)
    print("  total minutes of complete-layout recordings, per patient (min)")
    print(f"  {'span':<10}{'patients':>9}  {head_q} |{head_t}")
    longest_rows, count_rows = [], []
    for name, lo, hi in spans:
        totals, longest, n_rec = [], [], []
        for recs in by_patient.values():
            use = [
                r
                for r in recs
                if r.complete
                and r.minutes == r.minutes
                and in_span(r.day, lo, hi)
                and not (drop_possible_duplicates and id(r) in drop_possible_duplicates)
            ]
            if use:
                totals.append(sum(r.minutes for r in use))
                longest.append(max(r.minutes for r in use))
                n_rec.append(len(use))
        qs = " ".join(f"{c:>4}" for c in quantile_cells(totals))
        ts = " ".join(cell(sum(1 for v in totals if v >= t)).rjust(6) for t in thresholds)
        print(f"  {name:<10}{cell(len(totals)):>9}  {qs} |{ts}")
        lq = " ".join(f"{c:>4}" for c in quantile_cells(longest))
        lt = " ".join(cell(sum(1 for v in longest if v >= t)).rjust(6) for t in thresholds)
        longest_rows.append(f"  {name:<10}{cell(len(longest)):>9}  {lq} |{lt}")
        c = Counter("1" if n == 1 else "2" if n == 2 else "3-4" if n <= 4 else "5+" for n in n_rec)
        count_rows.append(
            f"  {name:<10}" + "".join(f"{cell(c[k]):>8}" for k in ("1", "2", "3-4", "5+"))
        )
    print(
        "\n  longest single complete recording per patient (min); a lower bound on contiguous time"
    )
    print(f"  {'span':<10}{'patients':>9}  {head_q} |{head_t}")
    print("\n".join(longest_rows))
    print("\n  number of complete recordings per patient in the span")
    print(f"  {'span':<10}{'1':>8}{'2':>8}{'3-4':>8}{'5+':>8}")
    print("\n".join(count_rows))


def day_label(day: int | None, max_day: int) -> str:
    if day is None:
        return "missing"
    return f"{max_day}+" if day >= max_day else str(day)


def layout_table(recs: list[Rec], max_day: int) -> None:
    print("\nRecordings and layout completeness by day (all patients pooled)")
    print(f"  {'day':<8}{'recordings':>11}{'complete':>10}{'incomplete':>11}{'no sidecar':>11}"
          f"{'patients':>10}{'with complete':>14}")  # fmt: skip
    labels = [str(d) for d in range(max_day)] + [f"{max_day}+", "missing"]
    for lab in labels:
        sub = [r for r in recs if day_label(r.day, max_day) == lab]
        if not sub:
            continue
        ok = [r for r in sub if r.sidecar == "ok"]
        print(f"  {lab:<8}{cell(len(sub)):>11}{cell(sum(r.complete for r in ok)):>10}"
              f"{cell(sum(not r.complete for r in ok)):>11}{cell(len(sub) - len(ok)):>11}"
              f"{cell(len({r.patient for r in sub})):>10}"
              f"{cell(len({r.patient for r in sub if r.complete})):>14}")  # fmt: skip


def duration_columns(recs: list[Rec]) -> None:
    for attr, name in (
        ("rec_dur_s", "recording_duration_seconds"),
        ("edf_dur_s", "adf_duration_seconds"),
    ):
        have = [
            r
            for r in recs
            if getattr(r, attr) == getattr(r, attr) and r.minutes == r.minutes and r.minutes > 0
        ]
        if not have:
            continue
        ratios = [getattr(r, attr) / (r.minutes * 60.0) for r in have]
        print(f"\nRatio  {name} / sidecar duration  (recordings with both: {cell(len(have))})")
        cells = []
        for lo, hi in zip(RATIO_BINS[:-1], RATIO_BINS[1:]):  # noqa: B905 (strict= needs Python 3.10)
            cells.append(f"[{lo:g}, {hi:g})={cell(sum(lo <= v < hi for v in ratios))}")
        print("  " + "  ".join(cells))


def possible_duplicates(recs: list[Rec]) -> set[int]:
    """Later copies of a recording with the same patient, day, channel layout and sample counts."""
    seen: set[tuple] = set()
    dup: set[int] = set()
    for r in recs:
        if not r.complete:
            continue
        k = (r.patient, r.day, r.signature)
        if k in seen:
            dup.add(id(r))
        seen.add(k)
    return dup


def by_cpc_tables(
    recs: list[Rec],
    cpc: dict[str, int | None],
    spans: list[tuple[str, int, float]],
    thresholds: list[float],
    max_day: int,
) -> None:
    print("\n" + "=" * 100)
    print("OUTCOME-LINKED TABLES (CPC at discharge). Do not tune the coverage rule on these.")
    print("=" * 100)
    groups = [str(k) for k in range(1, 6)] + ["missing"]
    patients: dict[str, list[Rec]] = defaultdict(list)
    for r in recs:
        patients[r.patient].append(r)

    def group(pid: str) -> str:
        return str(cpc[pid]) if cpc.get(pid) else "missing"

    print("\nPatients by CPC")
    print(f"  {'CPC':<8}{'patients':>9}{'>=1 complete':>14}{'all incomplete':>16}")
    for g in groups:
        ps = [p for p in patients if group(p) == g]
        if not ps:
            continue
        has = sum(any(r.complete for r in patients[p]) for p in ps)
        print(f"  {g:<8}{cell(len(ps)):>9}{cell(has):>14}{cell(len(ps) - has):>16}")

    for name, lo, hi in [s for s in spans if s[0] in ("days 1-2", "all days")]:
        print(f"\nPatients reaching each total (complete-layout minutes), {name}")
        print(f"  {'CPC':<8}{'>0':>6}" + "".join(f">={t:g}".rjust(7) for t in thresholds))
        for g in groups:
            tot = []
            for p in patients:
                if group(p) != g:
                    continue
                m = [
                    r.minutes
                    for r in patients[p]
                    if r.complete and r.minutes == r.minutes and in_span(r.day, lo, hi)
                ]
                if m:
                    tot.append(sum(m))
            if any(group(p) == g for p in patients):
                print(
                    f"  {g:<8}{cell(len(tot)):>6}"
                    + "".join(cell(sum(v >= t for v in tot)).rjust(7) for t in thresholds)
                )

    print("\nComplete / incomplete recordings by CPC and day (cells: complete (incomplete))")
    labels = [str(d) for d in range(max_day)] + [f"{max_day}+"]
    print(f"  {'CPC':<8}" + "".join(f"{'day ' + lab:>16}" for lab in labels))
    for g in groups:
        row = []
        for lab in labels:
            sub = [
                r
                for r in recs
                if group(r.patient) == g and day_label(r.day, max_day) == lab and r.sidecar == "ok"
            ]
            ok, bad = sum(r.complete for r in sub), sum(not r.complete for r in sub)
            row.append(f"{cell(ok)} ({cell(bad)})")
        if any(group(p) == g for p in patients):
            print(f"  {g:<8}" + "".join(f"{c:>16}" for c in row))


# ---- long-monitoring patients versus everyone else ---------------------------------------------
def suppress(counts: dict[str, int]) -> dict[str, str]:
    """Print-ready cells for one group. Cells under MIN_CELL (but not zero) show "<5". If exactly one
    cell is hidden, the smallest visible cell is hidden too ("*"), so the hidden one cannot be
    recovered by subtracting the others from the group total."""
    out = {k: cell(v) for k, v in counts.items()}
    hidden = [k for k, v in counts.items() if 0 < v < MIN_CELL]
    if len(hidden) == 1:
        visible = [(v, k) for k, v in counts.items() if v >= MIN_CELL]
        if visible:
            out[min(visible)[1]] = "*"
    return out


def rate_label(rate: float) -> str:
    if rate != rate:
        return "mixed/unknown"
    for r in RATE_CLASSES:
        if abs(rate - r) < 0.5:
            return f"{r:g} Hz"
    return "other"


def long_group_tables(
    recs: list[Rec], cpc: dict[str, int | None], long_min: float, with_cpc: bool, max_day: int
) -> None:
    by_p: dict[str, list[Rec]] = defaultdict(list)
    for r in recs:
        by_p[r.patient].append(r)

    def ok(r: Rec) -> bool:
        return r.sidecar == "ok" and r.minutes == r.minutes

    total_c = {p: sum(r.minutes for r in rs if r.complete and ok(r)) for p, rs in by_p.items()}
    total_any = {p: sum(r.minutes for r in rs if ok(r)) for p, rs in by_p.items()}
    groups = {
        "long": [p for p in by_p if total_c[p] >= long_min],
        "other": [p for p in by_p if total_c[p] < long_min],
    }
    lost = [p for p in by_p if total_any[p] >= long_min > total_c[p]]
    names = list(groups)

    def small(g: str) -> bool:
        return len(groups[g]) < MIN_CELL

    def row(label: str, cells: dict[str, str]) -> None:
        print(f"  {label:<46}" + "".join(f"{cells[g]:>26}" for g in names))

    def per_group(fn) -> dict[str, str]:
        return {g: ("<5" if small(g) else fn(groups[g])) for g in names}

    def complete_recs(ps: list[str]) -> list[Rec]:
        return [r for p in ps for r in by_p[p] if r.complete and ok(r)]

    print(
        f"\nLong-monitoring patients: total complete-layout minutes >= {long_min:g} (all days), against all others"
    )
    print(
        "  (every number below is a count, an hour total or a quantile; groups under 5 patients print <5)"
    )
    print(f"  {'':<46}" + "".join(f"{g:>26}" for g in names))
    row("patients", {g: cell(len(groups[g])) for g in names})
    row(
        "patients with a complete-layout recording",
        per_group(lambda ps: cell(sum(total_c[p] > 0 for p in ps))),
    )
    row("complete-layout recordings", per_group(lambda ps: cell(len(complete_recs(ps)))))
    row(
        "complete-layout hours (all days)",
        per_group(lambda ps: str(round(sum(total_c[p] for p in ps) / 60))),
    )

    def n_recordings(p: str) -> int:
        return sum(1 for r in by_p[p] if r.complete and ok(r))

    def bin_of(k: int) -> str:
        return "1" if k == 1 else "2" if k == 2 else "3-4" if k <= 4 else "5-9" if k <= 9 else "10+"

    print("  patients by number of complete recordings")
    for b in ("1", "2", "3-4", "5-9", "10+"):
        row(
            f"    {b} recording(s)",
            per_group(
                lambda ps, b=b: cell(
                    sum(n_recordings(p) > 0 and bin_of(n_recordings(p)) == b for p in ps)
                )
            ),
        )
    head_q = "/".join(f"p{q}" for q in QUANTILES)

    def qline(values: list[float]) -> str:
        return "/".join(quantile_cells(values))

    row(
        f"minutes per patient {head_q}",
        per_group(lambda ps: qline([total_c[p] for p in ps if total_c[p] > 0])),
    )
    row(
        f"longest single file (min) {head_q}",
        per_group(
            lambda ps: qline(
                [
                    max(r.minutes for r in by_p[p] if r.complete and ok(r))
                    for p in ps
                    if total_c[p] > 0
                ]
            )
        ),
    )

    def span_days(ps: list[str]) -> str:
        spans = []
        for p in ps:
            ds = [r.day for r in by_p[p] if r.complete and ok(r) and r.day is not None]
            if ds:
                spans.append(float(max(ds) - min(ds) + 1))
        return qline(spans)

    row(f"calendar days spanned {head_q}", per_group(span_days))
    row(
        "patients with >= 10 min on days 1-2",
        per_group(
            lambda ps: cell(
                sum(
                    sum(r.minutes for r in by_p[p] if r.complete and ok(r) and in_span(r.day, 1, 2))
                    >= 10
                    for p in ps
                )
            )
        ),
    )

    print("\n  share of each group's complete-layout hours, by day from arrest")
    labels = [str(d) for d in range(max_day)] + [f"{max_day}+", "missing"]
    for lab in labels:

        def share(ps: list[str], lab: str = lab) -> str:
            tot = sum(total_c[p] for p in ps)
            part = sum(r.minutes for r in complete_recs(ps) if day_label(r.day, max_day) == lab)
            return f"{100 * part / tot:.0f}%" if tot > 0 else "-"

        row(f"  day {lab}", per_group(share))

    print("\n  hardware and layout")
    for rl in [f"{r:g} Hz" for r in RATE_CLASSES] + ["other", "mixed/unknown"]:
        row(
            f"  complete recordings at {rl}",
            per_group(
                lambda ps, rl=rl: cell(sum(rate_label(r.rate) == rl for r in complete_recs(ps)))
            ),
        )

    def incomplete(ps: list[str]) -> list[Rec]:
        return [r for p in ps for r in by_p[p] if ok(r) and not r.complete]

    row("  incomplete-layout recordings", per_group(lambda ps: cell(len(incomplete(ps)))))
    row(
        "  incomplete-layout hours",
        per_group(lambda ps: str(round(sum(r.minutes for r in incomplete(ps)) / 60))),
    )
    print(
        f"  patients with >= {long_min:g} min in some layout but fewer in complete layouts "
        f"(lost by the full-layout rule): {cell(len(lost))}"
    )
    print(
        f"    their recorded hours in incomplete layouts: {round(sum(total_any[p] - total_c[p] for p in lost) / 60)}"
    )

    if any(r.sex for r in recs):
        print("\n  sex (patients)")
        sex_of = {p: next((r.sex for r in rs if r.sex), "") for p, rs in by_p.items()}
        cols = {
            g: suppress({k: sum(sex_of[p] == k for p in groups[g]) for k in ("F", "M", "")})
            for g in names
        }
        for k, lab in (("F", "F"), ("M", "M"), ("", "unknown")):
            row(f"  {lab}", {g: ("<5" if small(g) else cols[g][k]) for g in names})

    if not with_cpc:
        return
    print("\n" + "=" * 100)
    print(
        "OUTCOME-LINKED: CPC of long-monitoring patients against all others. Do not tune anything on this."
    )
    print(
        "(<5 = small cell; * = hidden as well so that a small cell cannot be recovered by subtraction)"
    )
    print("=" * 100)

    def cpc_group(p: str) -> str:
        c = cpc.get(p)
        return "missing" if not c else "1-2" if c <= 2 else "3" if c == 3 else "4-5"

    cols = {}
    for g in names:
        counts = {
            k: sum(cpc_group(p) == k for p in groups[g]) for k in ("1-2", "3", "4-5", "missing")
        }
        cols[g] = suppress(counts)
    print(f"  {'':<46}" + "".join(f"{g:>26}" for g in names))
    for k in ("1-2", "3", "4-5", "missing"):
        row(f"  CPC {k}", {g: ("<5" if small(g) else cols[g][k]) for g in names})
    d12 = {
        g: suppress(
            {
                k: sum(
                    cpc_group(p) == k
                    and sum(
                        r.minutes for r in by_p[p] if r.complete and ok(r) and in_span(r.day, 1, 2)
                    )
                    >= 10
                    for p in groups[g]
                )
                for k in ("1-2", "3", "4-5", "missing")
            }
        )
        for g in names
    }
    print("  with >= 10 complete min on days 1-2")
    for k in ("1-2", "3", "4-5", "missing"):
        row(f"  CPC {k}", {g: ("<5" if small(g) else d12[g][k]) for g in names})


def resolve_csv(path: Path) -> Path:
    if path.is_dir():
        path = path / "metadata.csv"
    if not path.is_file():
        raise CoverageError("metadata.csv not found at the given path")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("path", type=Path, help="metadata.csv, or the folder that holds it")
    ap.add_argument(
        "--with-cpc", action="store_true", help="also print the outcome-linked tables (by CPC)"
    )
    ap.add_argument("--spans", default="0,1,2,3,4,5+,1-2,1-3,0-3,all", help="day spans to pool")
    ap.add_argument("--thresholds", default="5,10,30,60,150,300", help="minute thresholds")
    ap.add_argument(
        "--max-day", type=int, default=5, help="days >= this are pooled in the by-day table"
    )
    ap.add_argument(
        "--long-min",
        type=float,
        default=150.0,
        help="complete-layout minutes (all days) that make a patient 'long-monitoring'",
    )
    ap.add_argument("--col", action="append", default=[], metavar="NAME=HEADER",
                    help=f"override a column header; names: {', '.join(DEFAULT_COLUMNS)}")  # fmt: skip
    args = ap.parse_args(argv)

    columns = dict(DEFAULT_COLUMNS)
    for item in args.col:
        name, _, header = item.partition("=")
        if name not in columns or not header:
            raise SystemExit(f"--col: use NAME=HEADER with NAME one of {', '.join(columns)}")
        columns[name] = header
    spans = [parse_span(t) for t in args.spans.split(",") if t.strip()]
    thresholds = [float(t) for t in args.thresholds.split(",") if t.strip()]

    try:
        recs, cpc, counts = load(resolve_csv(args.path), columns, args.with_cpc)
    except CoverageError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    patients: dict[str, list[Rec]] = defaultdict(list)
    for r in recs:
        patients[r.patient].append(r)
    print(
        f"metadata rows: {cell(counts['rows'])}   recordings used: {cell(len(recs))}   patients: {cell(len(patients))}"
    )
    for k, v in sorted(counts.items()):
        if k != "rows":
            print(f"  {k}: {cell(v)}")
    n_no = Counter(r.sidecar for r in recs)
    print(f"  sidecar missing: {cell(n_no['missing'])}   unreadable: {cell(n_no['unreadable'])}")
    n_complete = sum(r.complete for r in recs)
    print(f"  recordings with all 19 scalp channels: {cell(n_complete)}   without: "
          f"{cell(sum(r.sidecar == 'ok' and not r.complete for r in recs))}")  # fmt: skip
    print(
        f"  recordings with no/invalid days_from_arrest: {cell(sum(r.day is None for r in recs))}"
    )
    print(f"  complete recordings without a duration in the sidecar: "
          f"{cell(sum(r.complete and r.minutes != r.minutes for r in recs))}")  # fmt: skip

    layout_table(recs, args.max_day)
    coverage_table("Coverage of complete-layout recordings", patients, spans, thresholds)

    dup = possible_duplicates(recs)
    print(
        f"\nPossible duplicate recordings (same patient, day, channel layout and sample counts): {cell(len(dup))}"
    )
    if dup:
        keep = [s for s in spans if s[0] in ("days 1-2", "all days")]
        coverage_table(
            "  Coverage if those were removed (days 1-2 and all days only)",
            patients,
            keep,
            thresholds,
            dup,
        )

    print("\nPatients by number of days with at least 10 complete-layout minutes (days 0-3)")
    c: Counter[int] = Counter()
    for recs_p in patients.values():
        days = {
            d
            for d in range(4)
            if sum(
                r.minutes for r in recs_p if r.complete and r.day == d and r.minutes == r.minutes
            )
            >= 10
        }
        c[len(days)] += 1
    print("  " + "  ".join(f"{k} day(s)={cell(c[k])}" for k in range(5)))

    duration_columns(recs)
    long_group_tables(recs, cpc, args.long_min, args.with_cpc, args.max_day)
    if args.with_cpc:
        by_cpc_tables(recs, cpc, spans, thresholds, args.max_day)
    else:
        print(
            "\n(Outcome-linked tables not printed. Run again with --with-cpc once the rule is fixed.)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
