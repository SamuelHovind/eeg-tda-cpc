"""What data the study used, what it left out, and why. Outcome-blind, counts only.

Every file and every patient in metadata.csv ends in exactly one line, so the lines of a block add up
to its total. Cells of 1-4 show "<5", and a second cell shows "*" when one hidden cell could be
recovered from the total. Patients per CPC group: results/cohort_flow.csv and the CPC test.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from eegtda.cohort.metadata import eligible_ids, index_recordings, load_patients
from eegtda.cohort.reporting import MIN_CELL, mask_row
from eegtda.config import Config
from eegtda.paths import Paths

OVERLAP_S = 1.0  # file starts are known to the second
LOUD = 5  # an electrode this many times stronger than the median electrode is counted

REASONS = {  # Stage 1 codes (preprocessing/harmonize.py) in plain words
    "unreadable_edf": "EDF could not be read",
    "incomplete_layout": "EDF lacks some of the 19 electrodes",
    "duplicate_channel_mapping": "two channels with the same electrode name",
    "unknown_unit": "unknown voltage unit",
    "unsupported_rate": "sampling rate cannot be converted",
    "too_short": "shorter than half a second",
    "channel_length_mismatch": "electrodes of different length",
    "non_finite_samples": "invalid sample values",
}


def _n(v: int) -> str:
    return "<5" if 0 < v < MIN_CELL else str(v)


def _block(total: int, parts: dict[str, int]) -> dict[str, Any]:
    if sum(parts.values()) != total:
        raise AssertionError(f"data use: parts add to {sum(parts.values())}, not {total}")
    return {"total": _n(total), **mask_row({k: v for k, v in parts.items() if v})}


def _overlapping(rec: pd.DataFrame) -> pd.Series:
    """Files that start before the file before them (same patient and day) has ended: perhaps a shortened copy."""
    return rec["gap_from_previous_s"].astype(float) < -OVERLAP_S


def flat_all_the_time(cfg: Config) -> tuple[int, int]:
    """(cleaned files with an electrode that has no signal from start to end, all cleaned files), after
    Stage 1. No minute of such a file is usable. A dead electrode does this, and so does a recording
    reference on the scalp that is stored as zeros; the file does not tell which."""
    from eegtda.preprocessing.harmonize import load_qc

    paths, rec = Paths.from_config(cfg), index_recordings(cfg)
    rec = rec[rec["analysed"].astype(bool) & rec["patient_id"].isin(eligible_ids(cfg))]
    ids = [r for r in rec["recording_id"].astype(str) if paths.harmonized_meta(r).exists()]
    flat = [load_qc(cfg, r)["flat_fraction"] for r in ids]
    return sum(bool(len(f)) and bool((f[: max(len(f) - 1, 1)] > 0).all()) for f in flat), len(ids)  # the last bin can be cut short


def flat_warning(cfg: Config) -> str:
    """One line for the log and --status; empty if there is no such file."""
    n, total = flat_all_the_time(cfg)
    return f"LOOK: {_n(n)} of {_n(total)} cleaned files have an electrode without signal from start to end and cannot be used (docs, 4)." if n else ""


def _days(cfg: Config) -> str:
    return "-".join(str(d) for d in (min(cfg.cohort.analysis_days), max(cfg.cohort.analysis_days)))


def selection(cfg: Config) -> dict[str, Any]:
    """After Stage 0: which files and patients are selected, from the metadata and sidecars."""
    s = json.loads((Paths.from_config(cfg).cohort_dir / "summary.json").read_text(encoding="utf-8"))
    rec, pat, days = index_recordings(cfg), load_patients(cfg), _days(cfg)
    lo, hi = min(cfg.cohort.analysis_days), max(cfg.cohort.analysis_days)
    d, on = rec["days_from_arrest"], rec["in_analysis_days"].astype(bool)
    full = rec["eeg_complete"].astype(bool)
    files = {
        "SELECTED": int(rec["analysed"].sum()),
        f"recorded before day {lo}": int((~on & (d < lo)).sum()),
        f"recorded after day {hi}": int((~on & (d > hi)).sum()),
        "day after arrest unknown": int((~on & ~(d < lo) & ~(d > hi)).sum()),
        f"day {days}, but not all 19 electrodes": int((on & ~full).sum()),
        f"day {days}, copy of another file": int((on & full & ~rec["analysed"].astype(bool)).sum()),
        "row listed twice": s["n_exact_duplicate_rows_dropped"],
        "EDF or JSON file not found": s["n_files_not_found"],
        "JSON file unreadable": s["n_json_unreadable"],
        "EDF listed for several patients": s["n_edf_of_several_patients"],
        "row without ID or file name": s["n_rows"] - s["n_exact_duplicate_rows_dropped"] - len(rec)
        - s["n_files_not_found"] - s["n_json_unreadable"] - s["n_edf_of_several_patients"],
    }  # fmt: skip
    has = pat["patient_id"].isin(set(rec.loc[on, "patient_id"]))
    ok = pat["eligible"].astype(bool)
    patients = {"SELECTED": int(ok.sum()), f"no file found from day {days}": int((~ok & ~has).sum()),
                f"files from day {days}, but none with all 19 electrodes": int((~ok & has).sum())}  # fmt: skip
    a = rec[rec["analysed"]]
    rate = {f"{k:g} Hz" if k == k else "mixed or unknown": int(v)
            for k, v in a["eeg_fs_hz"].value_counts(dropna=False).sort_index().items()}  # fmt: skip
    return {
        "files": _block(s["n_rows"], files),
        "patients": _block(len(pat), patients),
        "selected files by sampling rate": _block(len(a), rate),
        "hours": {"in all files": round(float(rec["json_duration_s"].sum()) / 3600),
                  "in the selected files": round(float(a["json_duration_s"].sum()) / 3600)},
        "channels not used (number of files)": {k: _n(v) for k, v in s["unused_channels"].items()},
        "selected files that overlap the file before (perhaps a shortened copy)": _n(int(_overlapping(a).sum())),
        "metadata columns": {"used": ", ".join(s["columns_used"]), "not used": _n(s["n_columns_unused"])},
    }  # fmt: skip


def processing(cfg: Config, suppression_max: float) -> dict[str, Any]:
    """After Stage 4: what happened to the selected files, minutes and patients."""
    from eegtda.milestone1 import load

    paths = Paths.from_config(cfg)
    need = int(cfg.analysis_minutes)
    rec = index_recordings(cfg)
    ids = eligible_ids(cfg)
    rec = rec[rec["analysed"].astype(bool) & rec["patient_id"].isin(ids)]
    done = {p["id"]: p for p in load(cfg, ids)}
    files, patients, why, minutes, cut = Counter(), Counter(), Counter(), Counter(), 0
    used_days: Counter = Counter()
    several = no_signal = loud = twice = 0
    for pid, grp in rec.groupby("patient_id"):
        state = {}
        for rid in grp["recording_id"].astype(str):
            skip = paths.harmonized_skip(rid)
            if skip.exists():
                code = json.loads(skip.read_text(encoding="utf-8"))["reason"]
                state[rid] = REASONS.get(code, "could not be cleaned")
            elif not paths.harmonized_meta(rid).exists():
                state[rid] = "stopped by a program error"
            else:
                state[rid] = "ok"
                meta = json.loads(paths.harmonized_meta(rid).read_text(encoding="utf-8"))
                cut += bool(meta.get("source_truncated"))
        w = paths.windows(pid)
        usable: set[str] = set()
        n_usable = 0
        t = pd.DataFrame()
        if w.exists():
            t = pd.read_parquet(w)
            good = t["usable"].astype(bool)
            n_usable = int(good.sum())
            minutes["checked"] += len(t)
            minutes["usable"] += n_usable
            usable = set(t.loc[good, "recording_id"].astype(str))
            for flags in t.loc[~good, "artifact_flags"].fillna(""):
                why.update([f for f in str(flags).split(";") if f] or ["no reason stored"])
        p, chosen, quiet = done.get(pid), set(), False
        if p is not None:
            u = t[t["window_id"].isin(np.asarray(p["pn_window_id"]).tolist())]
            chosen = set(u["recording_id"].astype(str))
            quiet = float(p["pn_suppression"]) >= suppression_max
            if not quiet:
                minutes["used"] += len(u)
                used_days[" and ".join(f"day {int(d)}" for d in sorted(u["days_from_arrest"].unique()))] += 1
                several += len(chosen) > 1
                order = grp.sort_values("file_order")
                rids = order["recording_id"].astype(str).tolist()
                twice += any(o and {a, b} <= chosen for a, b, o in zip(rids, rids[1:], _overlapping(order)[1:]))
            patients[f"suppressed at least {suppression_max:.0%} of the time" if quiet else "ANALYSED"] += 1
            loud += (not quiet) and float(p.get("pn_loudest", 0)) > LOUD
            no_signal += (not quiet) and not np.isfinite(float(p["e1_total"]))
        elif "ok" not in state.values():
            patients["no file could be cleaned"] += 1
        elif w.exists() and n_usable < need:
            patients[f"fewer than {need} usable minutes"] += 1
        else:
            patients["stopped by a program error"] += 1
        for rid, st in state.items():
            files["patient left out: mostly suppressed" if quiet and st == "ok" else "USED" if rid in chosen else st if st != "ok" else "no usable minute" if rid not in usable
                  else "usable, but another file of the patient was enough" if p is not None
                  else "usable, but the patient has too few minutes in all"] += 1  # fmt: skip
    names = {"flatline": "flat signal", "extreme_amplitude": "very high amplitude", "high_frequency": "muscle",
             "line_noise": "mains noise"}  # fmt: skip
    who = _block(len(ids), dict(patients))
    days_shown = _block(patients["ANALYSED"], dict(used_days)) if who.get("ANALYSED") not in ("<5", "*") else "-"
    m = {"checked": minutes["checked"], "usable": minutes["usable"], "used in the analysis": minutes["used"]}
    return {
        "minutes per patient": f"{need} min",
        "selected files": _block(len(rec), dict(files)),
        "selected patients": who,
        "minutes": {k: _n(v) for k, v in m.items()},
        "minutes not usable, by reason (can have several)": {names.get(k, k.replace("_", " ")): _n(v)
                                                              for k, v in why.most_common()},
        "analysed patients by day of the minutes used": days_shown,  # its total would give a hidden number away
        "notes": {"analysed patients whose minutes come from several files": _n(several),
                  "analysed patients whose minutes come from two overlapping files (the halves may share signal)": _n(twice),
                  "analysed patients without the signal measure (too few clean 5 s pieces)": _n(no_signal),
                  f"analysed patients with one electrode over {LOUD} times as strong as the typical one (loose contact?)": _n(loud),
                  "cleaned files with an electrode without signal from start to end (no minute usable)": _n(flat_all_the_time(cfg)[0]),
                  "cleaned files that end before their header says (the rest is used)": _n(cut)},
    }  # fmt: skip


def table(rep: dict[str, Any], title: str) -> list[str]:
    out = [title]
    for block, rows in rep.items():
        if not isinstance(rows, dict):
            out.append(f"  {block}: {rows}")
            continue
        total = f": {rows['total']}" if "total" in rows else ""
        out.append(f"  {block}{total}")
        out += [f"    {v:>7}  {k}" if len(str(v)) < 8 else f"    {k}: {v}" for k, v in rows.items() if k != "total"]
    return out
