"""The secure-side suppression script: same rules as Stage 2, correct classes and flow, small cells
hidden, no identifiers, outcome columns only on request, read-only and standalone."""

import ast
import csv
import hashlib
import importlib.util
import os
import runpy
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from eegtda.windows.background import CHANNEL_RULES, background_features

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "suppression_counts.py"
MODERN = "Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2".split()
LEGACY = "Fp1 Fp2 F7 F3 Fz F4 F8 T3 C3 Cz C4 T4 T5 P3 Pz P4 T6 O1 O2".split()
FS, SECONDS = 256, 180  # three 60 s windows per recording


def _converter():
    spec = importlib.util.spec_from_file_location(
        "npz_conv", ROOT / "scripts" / "npz_to_viking_layout.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["npz_conv"] = mod
    spec.loader.exec_module(mod)
    return mod


def _signal(kind: str, rng, n_ch=19) -> np.ndarray:
    n = FS * SECONDS
    if kind == "continuous":
        return rng.normal(0, 20, (n_ch, n))
    x = rng.normal(0, 1, (n_ch, n))  # about 0.6 uV after filtering: suppressed, not flat
    if kind == "burst":
        for s in range(0, SECONDS, 3):  # 0.5 s of independent high-amplitude noise every 3 s
            x[:, s * FS : s * FS + FS // 2] = rng.normal(0, 40, (n_ch, FS // 2))
    return x


@pytest.fixture
def cohort(tmp_path):
    conv, rng = _converter(), np.random.default_rng(0)
    root = tmp_path / "data"
    (root / "edf").mkdir(parents=True)
    rows = []

    def add(pid, kind, day, cpc, labels=MODERN, name=None):
        name = name or f"{pid}.edf"
        if not (root / "edf" / name).exists():
            conv.write_edf(
                root / "edf" / name, labels, _signal(kind, rng, len(labels)), FS, "10.00.00"
            )
        rows.append({"patient_key": pid, "edf_file": f"edf/{name}", "days_from_arrest": day,
                     "cpc_discharge": cpc})  # fmt: skip

    for i in range(5):
        add(f"PATC{i}", "continuous", 1 + i % 2, 1, labels=LEGACY)
        add(f"PATS{i}", "suppressed", 1, 5)
        add(f"PATB{i}", "burst", 2, 4)
    add("PATX0", "continuous", 0, 1)  # day 0: outside the analysis days
    add("PATX1", "continuous", 1, 2, labels=MODERN[:-1])  # 18 channels
    add("PATC0", "continuous", 1, 1, name="PATC0.edf")  # same file again: a duplicate copy
    with open(root / "metadata.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return root / "metadata.csv"


def _run(csv_path, *extra):
    r = subprocess.run([sys.executable, "-I", str(SCRIPT), str(csv_path), *extra],
                       capture_output=True, text=True, cwd=csv_path.parent.parent, check=False)  # fmt: skip
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_same_background_rule_as_stage2(cfg):
    mod = runpy.run_path(str(SCRIPT))
    bg = cfg.windows.background
    rng = np.random.default_rng(1)
    for kind in ("continuous", "suppressed", "burst"):
        for _ in range(3):
            w = _signal(kind, rng)[:, : 60 * FS] * rng.uniform(0.3, 1.5)
            for rule, pct in mod["RULES"].items():
                ours = mod["background"](w, float(FS), pct)
                ref = background_features(w, float(FS), bg, rule)
                assert ours[0] == ref["background_class"] and ours[1] == pytest.approx(
                    ref["suppression_fraction"]
                )
    assert mod["RULES"] == CHANNEL_RULES
    # the script's constants are the config's
    assert (mod["SUPP_UV"], mod["SUPP_MIN_S"], mod["LOCAL_S"]) == (
        bg.suppression_threshold_uv, bg.suppression_min_duration_s, bg.local_window_s)  # fmt: skip
    assert mod["BANDPASS_HZ"] == tuple(cfg.preprocessing.bandpass_hz)
    assert mod["FLAT_UV"] == cfg.windows.artifact.flatline_max_uv


def test_ecg_at_high_heart_rate_hides_suppression_from_the_all_channel_rule():
    """Isoelectric EEG plus ECG on 4 temporal channels at 110/min: every stretch below 10 uV in all
    channels is shorter than 0.5 s, so the pipeline's current rule says 'continuous'."""
    mod = runpy.run_path(str(SCRIPT))
    t = np.arange(60 * FS) / FS
    ecg = sum(15 * np.exp(-(((t - b) / 0.012) ** 2)) for b in np.arange(0.3, 60, 60 / 110))
    x = np.random.default_rng(3).normal(0, 1, (19, t.size))
    x[[7, 11, 12, 16]] += ecg  # T7 T8 P7 P8
    for f in mod["filters"](float(FS)):
        x = mod["sosfiltfilt"](f, x, axis=1)
    x = mod["reference"](x, "average")
    assert mod["background"](x, float(FS), 100.0)[0] == "continuous"
    assert mod["background"](x, float(FS), 50.0)[0] == "suppressed"
    assert mod["background"](x, float(FS), 75.0)[0] == "suppressed"


def test_classes_flow_duplicates_and_day_filter(cohort):
    mod = runpy.run_path(str(SCRIPT))
    flow, win, _ = mod["analyse"](
        cohort, dict(mod["DEFAULT_COLUMNS"]), {1, 2}, 60.0, "average", False
    )
    assert flow["recordings analysed"] == 15
    assert flow["skipped: duplicate copy"] == 1 and flow["skipped: incomplete layout"] == 1
    assert "PATX0" not in win and "PATX1" not in win
    expect = {"C": "continuous", "S": "suppressed", "B": "burst_suppression"}
    for pid, ws in win.items():
        assert len(ws) == 3 and all(w["valid"] for w in ws)
        for rule in mod["RULES"]:  # clean synthetic data: every channel rule agrees
            assert {w["cls"][rule] for w in ws} == {expect[pid[3]]}, (pid, rule)
        amp = np.median([w["amp"] for w in ws])
        assert (amp < 2.5) if pid[3] == "S" else (amp > 2.5), pid
    subs = mod["subsets"](win, 60.0, [2.0], "median")
    assert subs[">= 2 min continuous"] == {f"PATC{i}" for i in range(5)}
    assert len(subs[">= 2 min valid (any class)"]) == 15


def test_report_counts_only_and_cpc_on_request(cohort):
    out = _run(cohort, "--minutes", "2")
    assert "PAT" not in out and ".edf" not in out and "10.00.00" not in out
    assert "CPC" not in out and "OUTCOME" not in out
    assert "<5" in out  # the duplicate / incomplete counts are hidden
    line = next(s for s in out.splitlines() if ">= 2 min continuous " in s)
    assert line.split()[-3:] == ["5", "5", "5"]  # all / 75pct / median channel rules
    assert "patients below 2.5 uV RMS" in out
    block = out.split("rule 'median'")[1].split("rule")[0] if "rule 'median'" in out else ""
    assert "0-2.5 uV" in out and block  # amplitude band x class table
    r = subprocess.run([sys.executable, "-I", str(SCRIPT), str(cohort), "--with-cpc"],
                       capture_output=True, text=True, check=False)  # fmt: skip
    assert r.returncode != 0 and "--rule" in r.stderr  # the CPC split needs a fixed rule
    out = _run(cohort, "--minutes", "2", "--with-cpc", "--rule", "median")
    assert "OUTCOME-LINKED" in out
    line = [s for s in out.splitlines() if ">= 2 min continuous " in s][-1]
    assert line.split()[-5:] == ["5", "5", "0", "0", "0"]  # all, CPC 1-2, 3, 4-5, missing


def test_folder_with_manifest_csv(cohort):
    manifest = cohort.parent / "manifest.csv"
    manifest.write_bytes(cohort.read_bytes())
    cohort.unlink()
    out = _run(cohort.parent, "--minutes", "2")  # the folder, not the file
    assert next(s for s in out.splitlines() if ">= 2 min continuous " in s).split()[-1] == "5"
    assert "flat channel" in out


def test_laplacian_and_limit_options(cohort):
    out = _run(cohort, "--reference", "laplacian", "--limit", "3", "--minutes", "2")
    assert "laplacian reference" in out and "first 3 recordings only" in out


def _snapshot(root: Path):
    return {str(p.relative_to(root)): (hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "",
                                       p.stat().st_mtime_ns) for p in sorted(root.rglob("*"))}  # fmt: skip


def test_runs_on_a_read_only_copy_and_changes_nothing(cohort):
    root = cohort.parent
    before, modes = _snapshot(root), {}
    for p in [root, *root.rglob("*")]:
        modes[p] = stat.S_IMODE(p.stat().st_mode)
        os.chmod(p, modes[p] & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    try:
        _run(cohort, "--minutes", "2")
    finally:
        for p, m in modes.items():
            os.chmod(p, m)
    assert _snapshot(root) == before


def test_script_has_no_write_operations_and_is_standalone():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    banned = {
        "write_text", "write_bytes", "write", "mkdir", "unlink", "rmdir", "rename", "replace", "touch", "remove",
        "removedirs", "rmtree", "copy", "copy2", "copyfile", "move", "symlink_to", "chmod", "truncate", "makedirs",
        "utime", "to_csv", "savetxt", "save", "savez", "dump", "tofile", "flush",
    }  # fmt: skip
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            assert name not in banned, f"possible write/delete call: {name}"
            if name in {"open", "memmap"}:
                modes = [a.value for a in node.args[1:2] if isinstance(a, ast.Constant)]
                modes += [
                    k.value.value
                    for k in node.keywords
                    if k.arg == "mode" and isinstance(k.value, ast.Constant)
                ]
                assert all(set(str(m)) <= {"r", "b", "t"} for m in modes), (
                    f"{name}() with mode {modes}"
                )
        elif isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported <= {"__future__", "argparse", "csv", "math", "re", "sys", "collections", "pathlib",
                        "numpy", "scipy"}, imported  # fmt: skip
    assert "--out" not in SCRIPT.read_text(encoding="utf-8")
