#!/usr/bin/env python3
"""Privacy-preserving structural summary of a folder of EDF / EDF+ files.

Reads ONLY the fixed-size EDF headers (never the signal data) and prints aggregated structure:
channel labels, sampling rates, units, calibration ranges, filters, durations, EDF variant.

It deliberately does NOT print: patient/recording ID fields, start dates or times, file names,
or folder names. It prints only counts of how many files had a non-empty patient/recording field.
Review the output before sharing it.

No third-party dependencies. Usage:
    python scripts/inspect_edf_structure.py <folder> [--recursive] [--max-signatures 10]
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _field(buf: bytes, start: int, length: int) -> str:
    return buf[start : start + length].decode("ascii", errors="replace").strip()


def _num(text: str, default: float = float("nan")) -> float:
    try:
        return float(text)
    except ValueError:
        return default


def parse_header(path: Path) -> dict[str, Any]:
    """Parse the EDF header. Never reads signal samples."""
    size = path.stat().st_size
    with open(path, "rb") as fh:
        fixed = fh.read(256)
        if len(fixed) < 256:
            raise ValueError("file shorter than 256-byte EDF header")
        ns = int(_field(fixed, 252, 4) or 0)
        ext = fh.read(256 * ns)
        if len(ext) < 256 * ns:
            raise ValueError("truncated signal header")

    reserved = _field(fixed, 192, 44)
    variant = "EDF+C" if reserved.startswith("EDF+C") else "EDF+D" if reserved.startswith("EDF+D") else "EDF"
    header_bytes = int(_num(_field(fixed, 184, 8), 256 * (ns + 1)))
    n_records = int(_num(_field(fixed, 236, 8), -1))
    record_dur = _num(_field(fixed, 244, 8))

    def col(offset_per_signal_start: int, width: int) -> list[str]:
        return [_field(ext, offset_per_signal_start + i * width, width) for i in range(ns)]

    # Column offsets inside the per-signal part of the header (each block is ns * width bytes).
    widths = [16, 80, 8, 8, 8, 8, 8, 80, 8, 32]
    starts, acc = [], 0
    for w in widths:
        starts.append(acc)
        acc += w * ns
    labels = col(starts[0], 16)
    dims = col(starts[2], 8)
    pmin = [_num(x) for x in col(starts[3], 8)]
    pmax = [_num(x) for x in col(starts[4], 8)]
    prefilter = col(starts[7], 80)
    nsamp = [int(_num(x, 0)) for x in col(starts[8], 8)]

    record_bytes = 2 * sum(nsamp)
    truncated = False
    if n_records < 0 and record_bytes > 0:  # recording length unknown in header: infer from size
        n_records = (size - header_bytes) // record_bytes
    elif record_bytes > 0 and size - header_bytes < n_records * record_bytes:
        truncated = True

    signals = [
        {
            "label": labels[i],
            "dim": dims[i],
            "pmin": pmin[i],
            "pmax": pmax[i],
            "prefilter": prefilter[i],
            "fs": (nsamp[i] / record_dur) if record_dur and record_dur > 0 else float("nan"),
        }
        for i in range(ns)
    ]
    return {
        "variant": variant,
        "n_signals": ns,
        "record_dur": record_dur,
        "n_records": n_records,
        "duration_h": (n_records * record_dur / 3600.0) if n_records >= 0 and record_dur > 0 else float("nan"),
        "has_patient_field": bool(_field(fixed, 8, 80)) and _field(fixed, 8, 80) not in {"X", "X X X X"},
        "has_recording_field": bool(_field(fixed, 88, 80)) and _field(fixed, 88, 80) not in {"X", "Startdate X X X X"},
        "has_annotation_signal": any(s["label"] == "EDF Annotations" for s in signals),
        "truncated": truncated,
        "signals": signals,
    }


def _fmt(x: float) -> str:
    return "?" if x != x else f"{x:g}"


def summarize(headers: list[dict[str, Any]], n_unreadable: int, max_signatures: int = 10) -> str:
    out: list[str] = []
    n = len(headers)
    out.append(f"Files read: {n}   unreadable: {n_unreadable}")
    out.append("EDF variants: " + ", ".join(f"{k}: {v}" for k, v in Counter(h["variant"] for h in headers).items()))
    out.append(f"Files with an 'EDF Annotations' channel: {sum(h['has_annotation_signal'] for h in headers)}")
    out.append(f"Files whose data part is shorter than the header claims (truncated): {sum(h['truncated'] for h in headers)}")
    out.append(
        f"Non-empty patient field: {sum(h['has_patient_field'] for h in headers)} files, "
        f"non-empty recording field: {sum(h['has_recording_field'] for h in headers)} files (contents NOT printed)"
    )
    out.append("Data-record duration (s): " + ", ".join(f"{_fmt(k)}: {v} files" for k, v in Counter(h["record_dur"] for h in headers).items()))

    durs = sorted(h["duration_h"] for h in headers if h["duration_h"] == h["duration_h"])
    if durs:
        out.append(
            f"Duration per file (h): min {durs[0]:.2f}, median {statistics.median(durs):.2f}, "
            f"max {durs[-1]:.2f}, total {sum(durs):.1f}"
        )

    out.append("")
    out.append("== Channel layouts (one line per distinct ordered list of label@Hz) ==")
    sigs = Counter(tuple((s["label"], s["fs"]) for s in h["signals"]) for h in headers)
    for k, (layout, count) in enumerate(sigs.most_common(max_signatures), start=1):
        out.append(f"[layout {k}] {count} files, {len(layout)} signals:")
        out.append("   " + ", ".join(f"{lab}@{_fmt(fs)}" for lab, fs in layout))
    if len(sigs) > max_signatures:
        out.append(f"... and {len(sigs) - max_signatures} further layouts")

    out.append("")
    out.append("== Per-label detail (across files) ==")
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for h in headers:
        for s in h["signals"]:
            by_label[s["label"]].append(s)
    for label, ss in sorted(by_label.items(), key=lambda kv: -len(kv[1])):
        fss = sorted({s["fs"] for s in ss})
        dims = sorted({s["dim"] for s in ss})
        pf = sorted({s["prefilter"] for s in ss if s["prefilter"]})
        pmins = [s["pmin"] for s in ss if s["pmin"] == s["pmin"]]
        pmaxs = [s["pmax"] for s in ss if s["pmax"] == s["pmax"]]
        out.append(
            f"{label!r}: {len(ss)} files; fs={[_fmt(x) for x in fss]}; unit={dims}; "
            f"physical range {_fmt(min(pmins)) if pmins else '?'}..{_fmt(max(pmaxs)) if pmaxs else '?'}; "
            f"prefilter={pf[:3]}{' ...' if len(pf) > 3 else ''}"
        )
    out.append("")
    out.append("Review this output before sharing. No patient/recording IDs, dates or file names are included.")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--recursive", action="store_true", help="include sub-folders")
    ap.add_argument("--max-signatures", type=int, default=10)
    args = ap.parse_args(argv)

    pattern = "**/*" if args.recursive else "*"
    files = sorted(p for p in args.folder.glob(pattern) if p.is_file() and p.suffix.lower() == ".edf")
    headers, bad = [], 0
    for p in files:
        try:
            headers.append(parse_header(p))
        except Exception:  # never echo the file name or error text (may identify the patient)
            bad += 1
    if not headers:
        print(f"No readable .edf files found (unreadable: {bad}).", file=sys.stderr)
        return 1
    print(summarize(headers, bad, args.max_signatures))
    return 0


if __name__ == "__main__":
    sys.exit(main())
