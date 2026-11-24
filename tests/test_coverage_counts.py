"""The secure-side coverage script: correct counts, small cells hidden, no identifiers, read-only."""

import ast
import hashlib
import json
import os
import re
import runpy
import stat
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "coverage_counts.py"
SCALP = (
    "Fp1 Fp2 F7 F3 Fz F4 F8 T3 C3 Cz C4 T4 T5 P3 Pz P4 T6 O1 O2".split()
)  # legacy names on purpose
AUX = ["EKG", "EMG1", "A1", "MK"]
EIGHT = ["F3", "F4", "P3", "P4", "O1", "O2", "T3", "T4"]


def _sidecar(
    path: Path, minutes: float, labels=SCALP, annotations=False, fs=256.0, ref_suffix=False
):
    ch = [
        {
            "label": f"{lab}-Ref" if ref_suffix else lab,
            "sample_count": int(minutes * 60 * fs),
            "sampling_rate_hz": fs,
        }
        for lab in labels
    ]
    ch += [{"label": a, "sample_count": int(minutes * 60), "sampling_rate_hz": 1.0} for a in AUX]
    if annotations:
        ch.append({"label": "EDF Annotations", "sample_count": 3, "sampling_rate_hz": 1.0})
    path.write_text(json.dumps({"channels": ch}), encoding="utf-8")


@pytest.fixture
def cohort(tmp_path):
    """10 patients. CPC 1 for p0-p4, CPC 5 for p5-p9.
    day 1: every patient, complete layout, 10*(i+1) min        -> 10 ... 100
    day 2: p0-p5, complete, 20 min each
    day 0: p0-p5, INCOMPLETE 8-channel layout, 30 min each      (5 of them CPC 1, 1 of them CPC 5)
    """
    root = tmp_path / "ds"
    root.mkdir()
    rows = []

    def add(pid, day, cpc, minutes, labels=SCALP, **kw):
        name = f"SECRETFILE_{pid}_{day}_{len(rows)}"
        _sidecar(root / f"{name}.json", minutes, labels, **kw)
        rows.append(
            {
                "edf_file": f"{name}.edf",
                "json_file": f"{name}.json",
                "recording_key": name,
                "patient_key": pid,
                "edf_sequence": len(rows),
                "cpc_discharge": cpc,
                "days_from_arrest": day,
                "recording_duration_seconds": minutes * 60 * (1.0 if day == 1 else 2.0),
            }
        )

    for i in range(10):
        pid, cpc = f"SECRETPATIENT{i}", ("1" if i < 5 else "5")
        add(pid, 1, cpc, 10 * (i + 1), annotations=(i % 2 == 0), ref_suffix=(i == 3))
        if i < 6:
            add(pid, 2, cpc, 20)
            add(pid, 0, cpc, 30, labels=EIGHT)
    csv_path = root / "metadata.csv"
    import csv

    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return csv_path


def _run(csv_path, *extra):
    r = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), str(csv_path), *extra],
        capture_output=True,
        text=True,
        cwd=csv_path.parent.parent,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    return r.stdout


def _row(out: str, title: str, label: str) -> list[str]:
    block = out.split(title, 1)[1]
    for line in block.splitlines():
        if line.startswith(f"  {label:<10}"):
            return line.split()
    raise AssertionError(f"{label!r} not found after {title!r}")


def test_counts_of_complete_layout_minutes(cohort):
    out = _run(cohort)
    # days 1-2 pooled minutes per patient: p0..p5 = 30,40,50,60,70,80; p6..p9 = 70,80,90,100
    row = _row(out, "total minutes of complete-layout recordings", "days 1-2")
    assert row[:3] == ["days", "1-2", "10"]  # 10 patients
    thresholds = row[row.index("|") + 1 :] if "|" in row else row[-6:]
    # >=5 >=10 >=30 >=60 >=150 >=300
    assert thresholds[-6:] == ["10", "10", "10", "7", "0", "0"]
    # day 1 alone: 10,20,...,100 -> >=30: 8, >=60: 5
    d1 = _row(out, "total minutes of complete-layout recordings", "day 1")
    assert d1[-6:] == ["10", "10", "8", "5", "0", "0"]


def test_incomplete_layouts_are_excluded_and_counted(cohort):
    out = _run(cohort)
    # day 0 holds the six 8-channel recordings: all incomplete, none complete
    line = next(
        ln for ln in out.splitlines() if ln.startswith("  0 ") and "11" not in ln.split()[0:1]
    )
    parts = line.split()
    assert parts[1:5] == ["6", "0", "6", "0"]
    # nothing from day 0 contributes minutes
    d0 = _row(out, "total minutes of complete-layout recordings", "day 0")
    assert d0[2] == "0"


def test_legacy_names_ref_suffix_and_annotation_channel(cohort):
    # p3 uses "-Ref" labels, even-numbered patients list EDF Annotations, all use T3/T4/T5/T6:
    # every day-1 recording must still count as complete
    out = _run(cohort)
    assert "recordings with all 19 scalp channels: 16" in out


def test_small_cells_are_hidden_and_no_identifiers_printed(cohort):
    out = _run(cohort, "--with-cpc")
    assert "<5" in out
    assert "SECRET" not in out
    assert ".edf" not in out and ".json" not in out
    # CPC 5 has one incomplete day-0 recording: shown as <5, never as 1
    line = next(ln for ln in out.splitlines() if ln.startswith("  5 ") and "(" in ln)
    assert "(<5)" in line


def test_cpc_tables_only_on_request(cohort):
    assert "OUTCOME-LINKED" not in _run(cohort)
    out = _run(cohort, "--with-cpc")
    assert "OUTCOME-LINKED" in out
    # five patients per CPC group, all with complete data -> counts of 5 are shown
    assert re.search(r"^  1\s+5\s+5\s+0", out, re.M)


def test_duration_column_ratio_and_possible_duplicates(cohort, tmp_path):
    out = _run(cohort)
    # recording_duration is 1x the sidecar duration on day 1 (10 recordings), 2x on days 0 and 2 (12)
    assert "[0.99, 1.01)=10" in out
    assert "[1.1, inf)=12" in out
    assert "Possible duplicate recordings" in out and "): 0" in out

    # add exact copies of five day-1 recordings -> flagged, and removed in the sensitivity table
    import csv

    with open(cohort, newline="") as fh:
        rows = list(csv.DictReader(fh))
    day1 = [r for r in rows if r["days_from_arrest"] == "1"][:5]
    for r in day1:
        copy = dict(r)
        copy["recording_key"] += "_copy"
        copy["json_file"] = r["json_file"]
        rows.append(copy)
    with open(cohort, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out2 = _run(cohort)
    assert "same patient, day, channel layout and sample counts): 5" in out2
    assert "Coverage if those were removed" in out2


def test_missing_and_unreadable_sidecars_and_bad_days_are_counted(cohort):
    import csv

    with open(cohort, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for k in range(5):
        r = dict(rows[k])
        r["recording_key"] = f"x{k}"
        r["json_file"] = f"gone{k}.json"
        r["days_from_arrest"] = "not-a-day" if k == 0 else r["days_from_arrest"]
        rows.append(r)
    with open(cohort, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (cohort.parent / "broken.json").write_text("{not json")
    out = _run(cohort)
    assert "sidecar missing: 5" in out
    assert "recordings with no/invalid days_from_arrest: <5" in out


def test_missing_column_is_an_error_without_values(cohort):
    text = cohort.read_text().replace("days_from_arrest", "dfa", 1)
    cohort.write_text(text)
    r = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), str(cohort)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 2
    assert "days_from_arrest" in r.stderr  # a header name, not data
    assert "SECRET" not in r.stderr


def test_folder_path_and_column_override(cohort):
    text = cohort.read_text().replace("days_from_arrest", "dfa", 1)
    cohort.write_text(text)
    out = _run(cohort.parent, "--col", "day=dfa")
    assert "recordings with all 19 scalp channels: 16" in out


# ---- long-monitoring patients against the rest ------------------------------------------------------
@pytest.fixture
def long_cohort(tmp_path):
    """14 long-monitoring patients (170 complete minutes each, 500 Hz, days 1-3), 28 short ones
    (one 20-min clip at 256 Hz) and 6 patients whose long monitoring sits in the 8-channel layout.
    CPC of the long patients: 6 x CPC 1, 3 x CPC 3, 5 x CPC 5 -> the CPC 3 cell is small."""
    import csv

    root = tmp_path / "lg"
    root.mkdir()
    rows = []

    def add(pid, day, cpc, minutes, sex, labels=SCALP, fs=256.0):
        name = f"SECRETFILE_{pid}_{day}_{len(rows)}"
        _sidecar(root / f"{name}.json", minutes, labels, fs=fs)
        rows.append(
            {
                "json_file": f"{name}.json",
                "patient_key": pid,
                "cpc_discharge": cpc,
                "days_from_arrest": day,
                "sex": sex,
            }
        )

    for i in range(14):
        cpc = "1" if i < 6 else "3" if i < 9 else "5"
        sex = "F" if i < 9 else "M"
        add(f"SECRETL{i}", 1, cpc, 20, sex, fs=500.0)
        add(f"SECRETL{i}", 2, cpc, 20, sex, fs=500.0)
        add(f"SECRETL{i}", 3, cpc, 130, sex, fs=500.0)
    for i in range(28):
        add(f"SECRETS{i}", 1, "1" if i < 10 else "3" if i < 14 else "5", 20, "F" if i % 2 else "M")
    for i in range(6):
        add(f"SECRETX{i}", 2, "5", 200, "M", labels=EIGHT)
        add(f"SECRETX{i}", 1, "5", 20, "M")
    with open(root / "metadata.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return root / "metadata.csv"


def _long_section(out: str) -> str:
    start = out.index("Long-monitoring patients")
    rest = out[start:]
    end = rest.find("OUTCOME-LINKED")
    return rest if end < 0 else rest[:end]


def _cols(section: str, label: str) -> list[str]:
    for line in section.splitlines():
        if line.strip().startswith(label):
            return line.split(label, 1)[1].split()
    raise AssertionError(f"{label!r} not in section")


def test_long_group_sizes_hours_and_lost_patients(long_cohort):
    sec = _long_section(_run(long_cohort))
    assert _cols(sec, "patients  ")[:2] == ["14", "34"]
    # 14 x 170 min = 39.7 h; 28 x 20 + 6 x 20 min = 11.3 h
    assert _cols(sec, "complete-layout hours (all days)") == ["40", "11"]
    assert _cols(sec, "complete-layout recordings") == ["42", "34"]
    # the six 8-channel monitors fall below the line because of the full-layout rule
    assert "(lost by the full-layout rule): 6" in sec
    assert "their recorded hours in incomplete layouts: 20" in sec
    assert _cols(sec, "incomplete-layout recordings") == ["0", "6"]


def test_long_group_rate_split_and_day_shares(long_cohort):
    sec = _long_section(_run(long_cohort))
    assert _cols(sec, "complete recordings at 500 Hz") == ["42", "0"]
    assert _cols(sec, "complete recordings at 256 Hz") == ["0", "34"]
    # long patients: 20 + 20 of 170 min fall on days 1 and 2, 130 of 170 on day 3
    assert _cols(sec, "day 1")[0] == "12%"
    assert _cols(sec, "day 3")[0] == "76%"
    assert _cols(sec, "patients with >= 10 min on days 1-2") == ["14", "34"]
    assert _cols(sec, "1 recording(s)") == ["0", "34"]
    assert _cols(sec, "3-4 recording(s)") == ["14", "0"]  # long patients each have 3 files


def test_long_group_sex_and_no_outcome_without_flag(long_cohort):
    out = _run(long_cohort)
    sec = _long_section(out)
    assert "OUTCOME-LINKED" not in out
    assert "CPC 1-2" not in out
    assert _cols(sec, "F")[0] == "9" and _cols(sec, "M")[0] == "5"
    assert "SECRET" not in out


def test_long_group_cpc_and_complementary_suppression(long_cohort):
    out = _run(long_cohort, "--with-cpc")
    cpc = out.split("OUTCOME-LINKED: CPC of long-monitoring patients", 1)[1]
    assert _cols(cpc, "CPC 1-2")[0] == "6"
    assert _cols(cpc, "CPC 3")[0] == "<5"  # 3 patients
    # the lone hidden cell would be recoverable as 14 - 6 - 5, so the smallest visible cell goes too
    assert _cols(cpc, "CPC 4-5")[0] == "*"
    assert "SECRET" not in out


def test_long_min_changes_the_line_and_tiny_groups_print_nothing(long_cohort):
    sec = _long_section(_run(long_cohort, "--long-min", "171"))
    assert _cols(sec, "patients  ")[0] == "0"
    assert _cols(sec, "complete-layout hours (all days)")[0] == "<5"
    sec2 = _long_section(_run(long_cohort, "--long-min", "30"))
    assert _cols(sec2, "patients  ")[:2] == ["14", "34"] or _cols(sec2, "patients  ")[0] == "14"


def test_suppress_helper():
    mod = runpy.run_path(str(SCRIPT))
    sup = mod["suppress"]
    assert sup({"a": 20, "b": 3, "c": 9}) == {"a": "20", "b": "<5", "c": "*"}
    assert sup({"a": 20, "b": 3, "c": 2}) == {"a": "20", "b": "<5", "c": "<5"}  # two hidden: enough
    assert sup({"a": 20, "b": 0, "c": 9}) == {"a": "20", "b": "0", "c": "9"}
    assert mod["rate_label"](500.0) == "500 Hz"
    assert mod["rate_label"](float("nan")) == "mixed/unknown"


# ---- read-only and standalone ---------------------------------------------------------------------
def _snapshot(root: Path):
    snap = {}
    for p in sorted(root.rglob("*")):
        st = p.stat()
        digest = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ""
        snap[str(p.relative_to(root))] = (digest, st.st_mtime_ns, st.st_size)
    return snap


def test_runs_on_a_read_only_copy_and_changes_nothing(cohort):
    root = cohort.parent
    before = _snapshot(root)
    modes = {}
    for p in [root, *root.rglob("*")]:
        modes[p] = stat.S_IMODE(p.stat().st_mode)
        os.chmod(p, stat.S_IMODE(p.stat().st_mode) & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    try:
        out = _run(cohort, "--with-cpc")
        assert "OUTCOME-LINKED" in out
    finally:
        for p, m in modes.items():
            os.chmod(p, m)
    assert _snapshot(root) == before


def test_script_has_no_write_operations():
    tree = ast.parse(SCRIPT.read_text())
    banned_calls = {
        "write_text", "write_bytes", "mkdir", "unlink", "rmdir", "rename", "replace", "touch", "remove", "removedirs",
        "rmtree", "copy", "copy2", "copyfile", "move", "symlink_to", "chmod", "truncate", "makedirs", "utime",
        "to_csv", "savetxt", "save", "savez", "dump",
    }  # fmt: skip
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            assert name not in banned_calls, f"possible write/delete call: {name}"
            if name == "open":
                mode = None
                if len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
                    mode = node.args[1].value
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                        mode = kw.value.value
                assert mode is None or set(str(mode)) <= {"r", "b", "t"}, (
                    f"open() with mode {mode!r}"
                )
    # output goes to the screen only
    assert "--out" not in SCRIPT.read_text()


def test_script_is_standalone():
    tree = ast.parse(SCRIPT.read_text())
    allowed = {
        "__future__",
        "argparse",
        "csv",
        "json",
        "math",
        "re",
        "sys",
        "collections",
        "pathlib",
        "numpy",
    }
    imported = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imported |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            imported.add((n.module or "").split(".")[0])
    assert imported <= allowed, imported - allowed


def test_main_importable_in_process(cohort, capsys):
    mod = runpy.run_path(str(SCRIPT))
    assert mod["main"]([str(cohort)]) == 0
    assert "Coverage of complete-layout recordings" in capsys.readouterr().out
