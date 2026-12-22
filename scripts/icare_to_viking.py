"""Fetch a small part of I-CARE (cardiac arrest coma EEG) and convert it to the VIKING layout.

For each of N randomly chosen patients: ONE recorded hour from 24-48 h after arrest that has all 19
scalp electrodes, written as EDF + JSON + metadata.csv, so the pipeline runs on it unchanged.

ACCESS. PhysioNet has withdrawn its files. I-CARE is now held by the Brain Data Science Platform
(https://bdsp.io/content/bdsp-icare/2.0/), which needs an approved account and a signed data use
agreement. This script contains no login: it calls the AWS command line tool, which uses the
credentials you have set up yourself. The agreement forbids passing on the data or record-level
extracts, so share only aggregate reports. The script prints counts only, never patient numbers.

Source layout (S3 folder or a local copy of it):
  <source>/0284/0284.txt                  Age, Sex, Hospital, ROSC, OHCA, TTM, CPC, ...
  <source>/0284/0284_001_004_EEG.hea/.mat  patient _ segment _ hour; WFDB header + MAT v4, int16

Choices:
  patients  random order fixed by --seed; an outcome is never used to choose a patient or an hour
  hour      random among those starting 24-47 h after arrest (-> days_from_arrest = 1), with all 19
            electrodes, at least --min-minutes long and at most 10 % missing samples
  units     header gain and baseline applied and taken as microvolts. The headers say "nu" (no unit),
            so compare amplitudes between hospitals with caution
  missing   samples coded -32768 are set to 0 uV; the artifact rules should then reject them
  CPC       assessed 3-6 months after arrest, NOT at discharge as in the VIKING data

Usage (Windows PowerShell; try 3 patients first, then rerun with 150, finished ones are kept):
  py -3.14 scripts/icare_to_viking.py s3://<YOUR-ACCESS-POINT-ALIAS>/<path>/training `
      --out F:/icare_viking --patients 3 --write-config configs/local_icare.yaml
  (already downloaded: give the local folder instead of s3://...)

Needs numpy, pandas, scipy; for s3:// also the AWS CLI v2 (https://aws.amazon.com/cli/).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from npz_to_viking_layout import (
    METADATA_COLUMNS,
    SCALP_OLD,
    ConversionError,
    _inside,
    hhmmss,
    sidecar,
    write_edf,
    write_local_config,
)
from scipy.io import loadmat

MISSING = -32768
MAX_MISSING = 0.10
CANONICAL = {"t7": "T3", "t8": "T4", "p7": "T5", "p8": "T6"} | {c.lower(): c for c in SCALP_OLD}
EEG_HEADER = re.compile(r"^(?P<stem>.+_(?P<segment>\d+)_(?P<hour>\d+)_EEG)\.hea$")


class SourceError(RuntimeError):
    """The source cannot be read at all (login, path, network): stop, do not skip patients."""


# --------------------------------------------------------------------------------------------
# sources: a local folder, or S3 through the user's own AWS command line tool
# --------------------------------------------------------------------------------------------
class LocalSource:
    def __init__(self, root: str) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise SourceError(f"folder not found: {root}")

    def patients(self) -> list[str]:
        return [p.name for p in self.root.iterdir() if p.is_dir()]

    def files(self, patient: str) -> list[str]:
        return [p.name for p in (self.root / patient).iterdir() if p.is_file()]

    def get(self, patient: str, name: str, folder: Path) -> Path:
        return self.root / patient / name


class S3Source:
    def __init__(self, url: str, profile: str | None, region: str) -> None:
        aws = shutil.which("aws")
        if aws is None:
            raise SourceError("the AWS command line tool (aws) is not installed or not on PATH")
        self.url = url.rstrip("/")
        self.aws = aws
        self.extra = ["--region", region] + (["--profile", profile] if profile else [])

    def _run(self, *args: str) -> str:
        r = subprocess.run(
            [self.aws, "s3", *args, *self.extra], capture_output=True, text=True, check=False
        )
        if r.returncode:
            reason = (r.stderr.strip().splitlines() or ["nothing found at this address"])[-1]
            raise SourceError(f"aws s3 {args[0]} failed: {reason}")
        return r.stdout

    def patients(self) -> list[str]:
        lines = (line.split() for line in self._run("ls", self.url + "/").splitlines())
        return [w[1].rstrip("/") for w in lines if len(w) == 2 and w[0] == "PRE"]

    def files(self, patient: str) -> list[str]:
        lines = (line.split(None, 3) for line in self._run("ls", f"{self.url}/{patient}/").splitlines())
        return [w[3] for w in lines if len(w) == 4]

    def get(self, patient: str, name: str, folder: Path) -> Path:
        target = folder / name
        self._run("cp", f"{self.url}/{patient}/{name}", str(target), "--only-show-errors")
        return target


# --------------------------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Header:
    fs: int
    n_samples: int
    rows: dict[str, int]  # electrode (SCALP_OLD name) -> row in the .mat array
    gain: list[float]
    baseline: list[float]
    labels: list[str]
    notes: dict[str, str]  # "start time", "end time", "utility frequency"


def read_header(path: Path) -> Header:
    lines = [s.strip() for s in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    notes = {}
    for s in lines:
        if s.startswith("#") and ":" in s:
            key, value = s.lstrip("# ").split(":", 1)
            notes[key.strip().lower()] = value.strip()
    body = [s for s in lines if s and not s.startswith("#")]
    try:
        first = body[0].split()
        n_signals, fs, n_samples = int(first[1]), float(first[2].split("/")[0]), int(first[3])
        signals = [s.split(None, 8) for s in body[1 : 1 + n_signals]]
        gain, baseline, labels = [], [], []
        for w in signals:
            m = re.match(r"([-+.\deE]+)(?:\(([-+\d]+)\))?", w[2])
            if m is None:
                raise ValueError("gain field")
            gain.append(float(m.group(1)) or 200.0)  # WFDB: 0 means the default, 200
            baseline.append(float(m.group(2) if m.group(2) is not None else w[4]))
            labels.append(w[8].strip())
    except (IndexError, ValueError) as e:
        raise ConversionError(f"unreadable header ({e})") from e
    if len(labels) != n_signals or fs != round(fs) or fs <= 0:
        raise ConversionError("header: signal count or sampling rate not usable")
    rows = {}
    for i, lab in enumerate(labels):
        name = CANONICAL.get(lab.lower())
        if name is not None:
            rows.setdefault(name, i)
    return Header(int(fs), n_samples, rows, gain, baseline, labels, notes)


def read_signal(path: Path, h: Header, max_minutes: float) -> tuple[np.ndarray, float]:
    """(19, T) in uV, whole seconds, in SCALP_OLD order; and the share of missing samples."""
    try:
        val = loadmat(path)["val"]
    except (KeyError, OSError, ValueError, TypeError) as e:
        raise ConversionError(f"unreadable .mat ({type(e).__name__})") from e
    if val.shape[0] != len(h.labels):
        raise ConversionError(".mat and header disagree on the number of signals")
    n = val.shape[1] // h.fs * h.fs
    if max_minutes > 0:
        n = min(n, int(max_minutes * 60) * h.fs)
    idx = [h.rows[c] for c in SCALP_OLD]
    raw = val[idx, :n]
    lost = raw == MISSING
    gain = np.array([h.gain[i] for i in idx], dtype=np.float32)[:, None]
    base = np.array([h.baseline[i] for i in idx], dtype=np.float32)[:, None]
    x = (raw.astype(np.float32) - base) / gain
    x[lost] = 0.0
    return x, float(lost.mean()) if lost.size else 1.0


def read_clinical(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            value = value.strip()
            out[key.strip().lower()] = "" if value.lower() in {"nan", "unknown", "none"} else value
    return out


def start_seconds(h: Header, hour: int) -> int:
    parts = h.notes.get("start time", "").split(":")
    try:
        hh, mm, ss = (int(float(p)) for p in parts)
        return hh * 3600 + mm * 60 + ss
    except ValueError:
        return hour * 3600


# --------------------------------------------------------------------------------------------
# one patient, then all
# --------------------------------------------------------------------------------------------
def convert_patient(
    source: LocalSource | S3Source, patient: str, out: Path, tmp: Path, a: argparse.Namespace,
    seen: Counter[str],
) -> dict | None:  # fmt: skip
    """Metadata row, or None with the reason counted in `seen`."""
    files = set(source.files(patient))
    hours = []
    for name in sorted(files):
        m = EEG_HEADER.match(name)
        if m and a.from_hour <= int(m["hour"]) < a.to_hour and m["stem"] + ".mat" in files:
            hours.append((name, m["stem"], int(m["hour"])))
    clinical = f"{patient}.txt"
    if not hours or clinical not in files:
        seen["no EEG in the time window" if not hours else "no clinical file"] += 1
        return None
    rng = np.random.default_rng([a.seed, *patient.encode()])
    reason = "no usable hour"
    for k in rng.permutation(len(hours))[: a.tries]:
        name, stem, hour = hours[k]
        try:
            h = read_header(source.get(patient, name, tmp))
            if len(h.rows) < len(SCALP_OLD):
                bipolar = sum("-" in lab for lab in h.labels) > len(h.labels) / 2
                reason = "bipolar channels only" if bipolar else "fewer than 19 electrodes"
                continue
            if h.n_samples / h.fs < a.min_minutes * 60:
                reason = "too short"
                continue
            x, lost = read_signal(source.get(patient, stem + ".mat", tmp), h, a.minutes)
            if lost > MAX_MISSING or x.shape[1] / h.fs < a.min_minutes * 60:
                reason = "too many missing samples" if lost > MAX_MISSING else "too short"
                continue
            rec = f"ICARE{patient}_0"
            chans = write_edf(
                out / "edf" / f"{rec}.edf", list(SCALP_OLD), x, h.fs, hhmmss(start_seconds(h, hour))
            )
        except ConversionError as e:
            reason = str(e)
            continue
        n_rec = x.shape[1] // h.fs
        (out / "json" / f"{rec}.json").write_text(json.dumps(sidecar(chans, n_rec, h.fs), indent=1))
        c = read_clinical(source.get(patient, clinical, tmp))
        return {
            "edf_file": f"edf/{rec}.edf",
            "json_file": f"json/{rec}.json",
            "recording_key": rec,
            "patient_key": f"ICARE{patient}",
            "edf_sequence": 0,
            "sex": c.get("sex", ""),
            "cpc_discharge": c.get("cpc", ""),
            "days_from_arrest": hour // 24,
            "recording_duration_seconds": float(n_rec),
            "dev_hour": hour,
            "dev_sfreq": h.fs,
            "dev_mains_hz": h.notes.get("utility frequency", ""),
            "dev_missing_share": round(lost, 5),
            "dev_hospital": c.get("hospital", ""),
            "dev_age": c.get("age", ""),
            "dev_rosc_min": c.get("rosc", ""),
            "dev_ohca": c.get("ohca", ""),
            "dev_shockable": c.get("shockable rhythm", c.get("vfib", "")),
            "dev_ttm": c.get("ttm", ""),
        }
    seen[reason] += 1
    return None


def run(a: argparse.Namespace) -> pd.DataFrame:
    out = a.out
    source = (
        S3Source(a.source, a.profile, a.region) if a.source.startswith("s3://") else LocalSource(a.source)
    )
    ids = sorted(p for p in source.patients() if re.fullmatch(r"\d+", p))
    if not ids:
        raise SourceError("no numbered patient folders here; point to the folder that holds 0284/ etc.")
    ids = [ids[i] for i in np.random.default_rng(a.seed).permutation(len(ids))]
    for sub in ("edf", "json", "rows"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    tmp = out / "download_tmp"
    settings = {
        k: getattr(a, k) for k in ("seed", "from_hour", "to_hour", "minutes", "min_minutes", "tries")
    }
    marker = out / "conversion.json"
    if marker.is_file() and json.loads(marker.read_text())["settings"] != settings:
        raise SourceError("--out holds a run with other settings; use a new folder")
    marker.write_text(json.dumps({"source": "I-CARE", "settings": settings}, indent=1))

    print(f"{len(ids)} patients at the source; looking for {a.patients}")
    rows: list[dict] = []
    seen: Counter[str] = Counter()
    for patient in ids:
        if len(rows) >= a.patients:
            break
        done = out / "rows" / f"{patient}.json"
        if done.is_file():  # finished earlier: a row, or the reason it was left out
            old = json.loads(done.read_text())
            if "left_out" in old:
                seen[old["left_out"]] += 1
            else:
                rows.append(old)
            continue
        tmp.mkdir(exist_ok=True)
        before = seen.copy()
        try:
            row = convert_patient(source, patient, out, tmp, a, seen)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)  # only this script's own temporary downloads
        if row is None:
            done.write_text(json.dumps({"left_out": next(iter(seen - before))}))
            continue
        done.write_text(json.dumps(row))
        rows.append(row)
        print(f"  {len(rows)}/{a.patients} converted, {sum(seen.values())} left out", flush=True)
    if not rows:
        raise SourceError(f"nothing converted; reasons: {dict(seen)}")
    meta = pd.DataFrame(rows).sort_values("patient_key", kind="stable")
    assert set(METADATA_COLUMNS) <= set(meta.columns)
    meta.to_csv(out / "metadata.csv", index=False)
    print(f"\nconverted: {len(meta)} patients, {meta['recording_duration_seconds'].sum() / 3600:.1f} h")
    print("sampling rates:", meta["dev_sfreq"].value_counts().to_dict())
    print("left out:", dict(seen) or "none")
    return meta


def write_config(repo: Path, target: Path, metadata_csv: Path) -> None:
    write_local_config(repo / "configs" / "default.yaml", target, metadata_csv)
    text = target.read_text(encoding="utf-8")
    text = text.replace("/npz_test", "/icare").replace("npz_test folders", "icare folders")
    text = text.replace("the npz TEST data", "the I-CARE subset")
    text = text.replace("npz_to_viking_layout.py", "icare_to_viking.py")
    target.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("source", help="s3://<access point>/<path>/training, or a local copy of it")
    p.add_argument("--out", type=Path, required=True, help="output folder, outside the repository")
    p.add_argument("--patients", type=int, default=150)
    p.add_argument("--minutes", type=float, default=60.0, help="keep at most this much (0 = all)")
    p.add_argument("--min-minutes", type=float, default=30.0, help="shortest hour accepted")
    p.add_argument("--from-hour", type=int, default=24)
    p.add_argument("--to-hour", type=int, default=48, help="hours after arrest, end not included")
    p.add_argument("--tries", type=int, default=4, help="hours tried per patient before giving up")
    p.add_argument("--seed", type=int, default=20261222)
    p.add_argument("--profile", default=None, help="AWS profile name, if not the default one")
    p.add_argument("--region", default="us-east-1")
    p.add_argument("--write-config", type=Path, default=None, help="e.g. configs/local_icare.yaml")
    a = p.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    if _inside(a.out.resolve(), repo):
        p.error("--out must be outside the repository")
    if a.write_config is not None and a.write_config.exists():
        print(f"{a.write_config} exists and is left as it is", file=sys.stderr)
        a.write_config = None
    try:
        run(a)
    except SourceError as e:
        print(f"stopped: {e}", file=sys.stderr)
        return 1
    if a.write_config is not None:
        write_config(repo, a.write_config, a.out / "metadata.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
