import ast
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from eegtda.preprocessing.rate_check import rate_hypotheses, verdict

from .edf_writer import write_edf


def _eeg(true_rate, seconds, line_hz=50.0, rng=None, amp=8.0):
    """1/f-ish background plus mains interference, sampled at the TRUE rate."""
    rng = rng or np.random.default_rng(0)
    n = int(true_rate * seconds)
    white = np.fft.rfft(rng.normal(size=n))
    f = np.fft.rfftfreq(n, 1 / true_rate)
    f[0] = f[1]
    x = np.fft.irfft(white / np.sqrt(f), n) * 30
    x /= x.std() / 20
    return x + amp * np.sin(2 * np.pi * line_hz * np.arange(n) / true_rate)


def test_declared_rate_is_confirmed():
    x = _eeg(500, 60)
    assert verdict(rate_hypotheses(x, 500.0), 500.0) == "declared"
    x = _eeg(256, 60, line_hz=60.0)
    assert verdict(rate_hypotheses(x, 256.0), 256.0) == "declared"


def test_wrong_declared_rate_is_named():
    # acquired at 256 Hz, header says 500: the 50 Hz line appears at 97.7 Hz
    x = _eeg(256, 60)
    assert verdict(rate_hypotheses(x, 500.0), 500.0) == "other:256"
    # acquired at 500 Hz, header says 256: line at 25.6 Hz
    x = _eeg(500, 60)
    assert verdict(rate_hypotheses(x, 256.0), 256.0) == "other:500"


def test_second_harmonic_is_not_mistaken_for_a_half_rate():
    """Declared 1000 Hz, truly 1000 Hz, with a 100 Hz harmonic stronger than the 50 Hz line.
    A 500 Hz file would also put its line at 100 Hz; the line at 50 Hz settles it."""
    n = 1000 * 60
    t = np.arange(n) / 1000
    x = _eeg(1000, 60, amp=3.0) + 12.0 * np.sin(2 * np.pi * 100 * t)
    assert verdict(rate_hypotheses(x, 1000.0), 1000.0) == "declared"
    # same data without the fundamental (notch filtered): cannot be told from a 500 Hz file
    y = _eeg(1000, 60, amp=0.0) + 12.0 * np.sin(2 * np.pi * 100 * t)
    assert verdict(rate_hypotheses(y, 1000.0), 1000.0) == "harmonic?:500"


def test_no_line_means_silent_not_wrong():
    x = _eeg(500, 60, amp=0.0)
    assert verdict(rate_hypotheses(x, 500.0), 500.0) == "none"


def test_short_or_empty_input():
    assert rate_hypotheses(np.zeros(10), 500.0) == []
    assert verdict([], 500.0) == "none"


def _load_script():
    return runpy.run_path(str(Path(__file__).resolve().parent.parent / "scripts" / "check_sampling_rate.py"))


def test_cli_prints_counts_only(tmp_path, capsys):
    for i in range(6):
        write_edf(tmp_path / f"SECRET{i}.edf", [("Fp1", 500.0, _eeg(500, 40, rng=np.random.default_rng(i)))])
        (tmp_path / f"SECRET{i}.json").write_text(json.dumps(
            {"channels": [{"label": "Fp1", "sampling_rate_hz": 500.0 if i else 256.0}]}))  # fmt: skip
    for i in range(3):
        write_edf(tmp_path / f"OTHER{i}.edf", [("Fp1", 256.0, _eeg(256, 40, rng=np.random.default_rng(i)))])
    ns = _load_script()
    assert ns["main"]([str(tmp_path), "--seconds", "30"]) == 0
    out = capsys.readouterr().out
    assert "SECRET" not in out and "OTHER" not in out  # no file names
    assert "EDF files found: 9" in out
    assert "500 Hz" in out and "256 Hz" in out
    assert "declared=" in out
    assert re.search(r"differs=\s*<5", out)  # the one sidecar that disagrees, as a suppressed small cell


def test_script_is_standalone():
    """It is copied alone into a secure environment: no repo imports, numpy only."""
    src = (Path(__file__).resolve().parent.parent / "scripts" / "check_sampling_rate.py").read_text()
    tree = ast.parse(src)
    mods = {
        (n.module or "").split(".")[0] if isinstance(n, ast.ImportFrom) else a.name.split(".")[0]
        for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in (getattr(n, "names", None) or [None])
    }  # fmt: skip
    assert not ({"eegtda", "scipy", "mne", "pandas", "tests"} & mods), mods


def test_script_runs_alone_from_an_empty_folder(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    shutil.copy(Path(__file__).resolve().parent.parent / "scripts" / "check_sampling_rate.py", work)
    data = tmp_path / "data"
    data.mkdir()
    write_edf(data / "a.edf", [("T3", 256.0, _eeg(256, 40))])
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    run = subprocess.run([sys.executable, "-I", "check_sampling_rate.py", str(data), "--seconds", "30"],
                         cwd=work, env=env, capture_output=True, text=True)  # fmt: skip
    assert run.returncode == 0, run.stderr
    assert "EDF files found: 1" in run.stdout and "declared=" in run.stdout


def test_script_agrees_with_the_library_module():
    """The standalone copy must not drift from preprocessing.rate_check."""
    ns = _load_script()
    for true, declared, line in ((500, 500, 50.0), (256, 500, 50.0), (500, 256, 50.0), (256, 256, 60.0), (500, 500, 0.0)):
        x = _eeg(true, 60, line_hz=line or 50.0, amp=8.0 if line else 0.0)
        lib = verdict(rate_hypotheses(x, float(declared)), float(declared))
        alone = ns["verdict"](ns["hypotheses"](x, float(declared)), float(declared))
        assert lib == alone, (true, declared, lib, alone)


def test_script_peak_histogram_and_matching_verdict(tmp_path, capsys):
    ns = _load_script()
    x = _eeg(500, 60)  # 50 Hz line
    f, p = ns["welch_psd"](x, 500.0, 500 * 16)
    assert abs(ns["top_peak"](f, p, 500.0) - 50.0) < 0.2
    assert ns["top_peak"](*ns["welch_psd"](_eeg(500, 60, amp=0.0), 500.0, 500 * 16), 500.0) is None
    for i in range(6):
        write_edf(tmp_path / f"f{i}.edf", [("Fp1", 500.0, _eeg(500, 40, rng=np.random.default_rng(i)))])
    assert ns["main"]([str(tmp_path), "--seconds", "30"]) == 0
    out = capsys.readouterr().out
    assert "Strongest narrow-band peak" in out and "50 Hz=6" in out
