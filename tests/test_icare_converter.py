"""scripts/icare_to_viking.py on made-up files in the I-CARE layout (no real data)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import icare_to_viking as ic  # noqa: E402

from eegtda.preprocessing.edf import EdfFile  # noqa: E402

FS = 200
GAIN, BASE = 10.0, 5


def make_patient(root: Path, pid: str, hours: list[int], labels: list[str], cpc: int = 5, missing=0.0):
    d = root / pid
    d.mkdir(parents=True)
    (d / f"{pid}.txt").write_text(
        f"Patient: {pid}\nHospital: A\nAge: 53\nSex: Male\nROSC: nan\nOHCA: True\n"
        f"Shockable Rhythm: False\nTTM: 33\nOutcome: Poor\nCPC: {cpc}\n"
    )
    rng = np.random.default_rng(int(pid))
    for s, hour in enumerate(hours, 1):
        n = 60 * FS + 57  # not a whole number of seconds
        val = rng.integers(-300, 300, size=(len(labels), n)).astype(np.int16)
        val[0, : int(missing * n)] = ic.MISSING
        if missing > 0.5:
            val[:] = ic.MISSING
        stem = f"{pid}_{s:03d}_{hour:03d}_EEG"
        savemat(d / f"{stem}.mat", {"val": val}, format="4")
        sig = [f"{stem}.mat 16+24 {GAIN}({BASE})/nu 16 0 {v[0]} 0 0 {lab}" for v, lab in zip(val, labels, strict=True)]
        (d / f"{stem}.hea").write_text(
            "\n".join([f"{stem} {len(labels)} {FS} {n}", *sig, "#Utility frequency: 60",
                       f"#Start time: {hour}:07:23", f"#End time: {hour}:08:23"]) + "\n"
        )  # fmt: skip


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "training"
    shuffled = ["Pz", "Oz", *[c for c in ic.SCALP_OLD if c != "Pz"], "Fpz"]
    make_patient(root, "0284", [4, 25, 30], shuffled, cpc=1)
    make_patient(root, "0286", [24], [{"T3": "T7"}.get(c, c) for c in ic.SCALP_OLD], missing=0.05)
    make_patient(root, "0296", [5, 60], list(ic.SCALP_OLD))  # nothing at 24-48 h
    make_patient(root, "0299", [26], list(ic.SCALP_OLD[:10]))  # incomplete
    make_patient(root, "0303", [26], list(ic.SCALP_OLD), missing=1.0)
    make_patient(root, "0306", [26], [f"Fp1-F{i}" for i in range(18)])
    return root


ARGS = ["--patients", "10", "--min-minutes", "0.5"]


def test_values_names_and_metadata(source, tmp_path, capsys):
    out = tmp_path / "out"
    assert ic.main([str(source), "--out", str(out), *ARGS]) == 0
    text = capsys.readouterr().out
    assert "2 patients" in text and "0284" not in text and "0286" not in text
    for reason in ("time window", "fewer than 19", "missing samples", "bipolar"):
        assert reason in text
    meta = pd.read_csv(out / "metadata.csv", dtype=str).set_index("patient_key")
    assert set(meta.index) == {"ICARE0284", "ICARE0286"}
    row = meta.loc["ICARE0284"]
    assert row["days_from_arrest"] == "1" and row["cpc_discharge"] == "1" and row["sex"] == "Male"
    # the EDF holds the right row of the source array, in uV
    hour = int(row["dev_hour"])
    stem = next((source / "0284").glob(f"*_{hour:03d}_EEG.mat"))
    val = ic.loadmat(stem)["val"]
    x = EdfFile(out / row["edf_file"]).read("Pz")
    np.testing.assert_allclose(x, (val[0, : 60 * FS] - BASE) / GAIN, atol=0.01)
    side = json.loads((out / row["json_file"]).read_text())
    assert [c["label"] for c in side["channels"]] == list(ic.SCALP_OLD)
    assert not (out / "download_tmp").exists()


def test_rerun_keeps_finished_patients_and_refuses_new_settings(source, tmp_path):
    out = tmp_path / "out"
    ic.main([str(source), "--out", str(out), "--patients", "1", "--min-minutes", "0.5"])
    first = pd.read_csv(out / "metadata.csv")
    stamp = (out / first["edf_file"][0]).stat().st_mtime_ns
    ic.main([str(source), "--out", str(out), *ARGS])
    assert len(pd.read_csv(out / "metadata.csv")) == 2
    assert (out / first["edf_file"][0]).stat().st_mtime_ns == stamp
    assert ic.main([str(source), "--out", str(out), *ARGS, "--seed", "1"]) == 1


@pytest.mark.skipif(os.name == "nt", reason="uses a shell-script stand-in for aws")
def test_s3_route_with_a_stand_in_for_aws(source, tmp_path, monkeypatch, capsys):
    fake = tmp_path / "bin" / "aws"
    fake.parent.mkdir()
    fake.write_text(
        f"#!{sys.executable}\nimport sys, shutil, pathlib\n"
        f"root = pathlib.Path({str(source)!r}); a = sys.argv[1:]\n"
        "assert a[0] == 's3' and '--region' in a\n"
        "p = root / a[2].split('/training', 1)[1].strip('/')\n"
        "if 'denied' in a[2]: sys.exit('An error occurred (AccessDenied)')\n"
        "if a[1] == 'cp': shutil.copy(p, a[3])\n"
        "else:\n"
        "    for q in p.iterdir():\n"
        "        print(f'    PRE {q.name}/' if q.is_dir() else f'2023-06-04 10:00:00 {q.stat().st_size} {q.name}')\n"
    )
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(fake.parent))
    assert ic.main(["s3://alias/x/training", "--out", str(tmp_path / "o"), *ARGS]) == 0
    assert len(pd.read_csv(tmp_path / "o" / "metadata.csv")) == 2
    assert ic.main(["s3://denied/training", "--out", str(tmp_path / "o2"), *ARGS]) == 1
    assert "AccessDenied" in capsys.readouterr().err
