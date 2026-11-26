"""Convert the 250 Hz npz test recordings into the VIKING dataset layout (EDF + JSON + metadata.csv).

DEVELOPMENT ONLY. The npz set (EEG-250Hz_v1.0, from an earlier project) exists to build and
debug the pipeline end to end; the real data are EDF files read by Stage 0/1 as documented in
docs/dataset.md. Converting to the same layout means the pipeline runs unchanged: nothing in
src/ knows about npz.

Source layout (one or more folders, e.g. .../EEG-250Hz_train/train and .../EEG-250Hz_valid/valid):
  metadata.csv               patient_id, file, age, sex, duration_s, n_samples, n_seizures, n_channels
  patient_XXXXXX.npz         eeg (38, T) float32 in volts, sr () = 250, channels (38,) <U6,
                             labels_sec (T/sr,) uint8
  patient_XXXXXX_events.json [{start_s, end_s, duration_s}, ...]   (seizures; not used by the pipeline)

The 38 channels are 20 referential (the 19 of 10-20 + Oz) and 18 bipolar derivations of them.
Written: the 19 scalp channels + Oz (an extra the pipeline must ignore, like EKG/A1/A2 in the
real files), in microvolts, 16-bit EDF, 1 s records, native 250 Hz (250 -> 128 Hz is an
integer-ratio resample in Stage 1).

Output layout (what Stage 0 expects; column headers as in the real metadata.csv):
  <out>/metadata.csv         edf_file, json_file, recording_key, patient_key, edf_sequence, sex,
                             cpc_discharge, days_from_arrest, recording_duration_seconds,
                             + dev_* columns (ignored by the pipeline)
  <out>/edf/<rec>.edf
  <out>/json/<rec>.json      {"channels": [{label, physical_dimension, physical_min/max,
                             digital_min/max, sample_count, samples_per_data_record,
                             sampling_rate_hz}, ...]}
  <out>/conversion.json      settings, seed and counts

The npz set has no outcome or timing, so these are SYNTHETIC and meaningless:
  cpc_discharge     drawn at random (seeded) from a CPC mix like a post-arrest cohort, a few blank.
                    Any CPC difference found on this data is a false positive by construction,
                    which makes it a useful null check, never a result.
  days_from_arrest  mostly 1 or 2; a small share 0 or 3 so the day 1-2 selection has something
                    to exclude.
  header start time random hh.mm.ss (the start date is never read by the pipeline).
Some patients get modern channel names (T7/T8/P7/P8) instead of T3/T4/T5/T6, as in the real
data, so the alias mapping is exercised. With --files-per-patient > 1 a recording is cut into
consecutive EDFs (same day, edf_sequence 0, 1, ...), as for patients with several files.

Usage (Windows example):
  python scripts/npz_to_viking_layout.py ^
      F:/testdata_np/EEG-250Hz_v1.0/EEG-250Hz_train/train ^
      F:/testdata_np/EEG-250Hz_v1.0/EEG-250Hz_valid/valid ^
      --out F:/testdata_np/viking_layout --max-minutes 30 --write-config configs/local_npz.yaml
Then:
  eegtda run 0 --config configs/local_npz.yaml
  eegtda run 1 --config configs/local_npz.yaml --allow-proposed   (and so on)

Requires numpy and pandas only. Re-running skips EDFs that already exist (use --overwrite).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SCALP_OLD = ("Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4",
             "T5", "P3", "Pz", "P4", "T6", "O1", "O2")  # fmt: skip
EXTRA = ("Oz",)
MODERN = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
VOLT_TO_UV = 1e6

# CPC mix of a post-arrest cohort (roughly: good outcome ~ 45 %, death ~ 40 %); synthetic anyway
CPC_LEVELS = (1, 2, 3, 4, 5)
CPC_PROBS = (0.35, 0.10, 0.10, 0.05, 0.40)
CPC_BLANK_FRACTION = 0.02
DAY_LEVELS = (0, 1, 2, 3)
DAY_PROBS = (0.04, 0.48, 0.44, 0.04)

METADATA_COLUMNS = (
    "edf_file", "json_file", "recording_key", "patient_key", "edf_sequence", "sex",
    "cpc_discharge", "days_from_arrest", "recording_duration_seconds",
)  # fmt: skip


class ConversionError(ValueError):
    pass


# --------------------------------------------------------------------------------------------
# EDF writing
# --------------------------------------------------------------------------------------------
def _pad(text: str, n: int) -> bytes:
    b = text.encode("ascii")
    if len(b) > n:
        raise ConversionError(f"EDF header field too long: {text!r} > {n} chars")
    return b.ljust(n)


def physical_range_uv(x: np.ndarray, floor_uv: float = 100.0) -> float:
    """Symmetric physical range (integer uV) covering the channel without clipping."""
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return float(max(math.ceil(peak * 1.001), floor_uv))


@dataclass(frozen=True)
class EdfChannel:
    label: str
    physical_max: float  # symmetric: physical_min = -physical_max
    n_per_record: int


def write_edf(
    path: Path, labels: list[str], data_uv: np.ndarray, fs: int, start_time: str
) -> list[EdfChannel]:
    """Plain EDF, 16-bit, 1 s records. data_uv: (n_channels, n_samples), n_samples a multiple of fs."""
    n_ch, n = data_uv.shape
    if n % fs:
        raise ConversionError("number of samples must be a whole number of seconds")
    n_rec = n // fs
    chans = [EdfChannel(lab, physical_range_uv(data_uv[i]), fs) for i, lab in enumerate(labels)]

    head = bytearray()
    head += _pad("0", 8) + _pad("X X X X", 80) + _pad("Startdate X X X X", 80)
    head += _pad("01.01.00", 8) + _pad(start_time, 8) + _pad(str(256 * (n_ch + 1)), 8)
    head += _pad("", 44) + _pad(str(n_rec), 8) + _pad("1", 8) + _pad(str(n_ch), 4)
    for width, values in (
        (16, [c.label for c in chans]),
        (80, ["AgAgCl electrode"] * n_ch),
        (8, ["uV"] * n_ch),
        (8, [f"{-c.physical_max:.0f}" for c in chans]),
        (8, [f"{c.physical_max:.0f}" for c in chans]),
        (8, ["-32768"] * n_ch),
        (8, ["32767"] * n_ch),
        (80, ["HP:0.0Hz LP:0.0Hz"] * n_ch),
        (8, [str(fs)] * n_ch),
        (32, [""] * n_ch),
    ):
        for v in values:
            head += _pad(v, width)
    assert len(head) == 256 * (n_ch + 1)

    # digital = (phys - pmin) / (pmax - pmin) * (dmax - dmin) + dmin
    dig = np.empty((n_ch, n), dtype="<i2")
    for i, c in enumerate(chans):
        scaled = (data_uv[i].astype(np.float64) + c.physical_max) / (
            2 * c.physical_max
        ) * 65535.0 - 32768.0
        dig[i] = np.clip(np.round(scaled), -32768, 32767).astype("<i2")
    # record r holds samples [r*fs, (r+1)*fs) of every channel, channel after channel
    records = dig.reshape(n_ch, n_rec, fs).transpose(1, 0, 2)
    with open(path, "wb") as fh:
        fh.write(bytes(head))
        fh.write(np.ascontiguousarray(records).tobytes())
    return chans


def sidecar(chans: list[EdfChannel], n_rec: int, fs: int) -> dict:
    return {
        "channels": [
            {
                "label": c.label,
                "physical_dimension": "uV",
                "physical_min": -c.physical_max,
                "physical_max": c.physical_max,
                "digital_min": -32768,
                "digital_max": 32767,
                "sample_count": c.n_per_record * n_rec,
                "samples_per_data_record": c.n_per_record,
                "sampling_rate_hz": float(fs),
            }
            for c in chans
        ]
    }


# --------------------------------------------------------------------------------------------
# npz reading
# --------------------------------------------------------------------------------------------
def read_npz(path: Path) -> tuple[np.ndarray, int, list[str]]:
    """(20, T) float32 in uV (19 scalp + Oz, source order SCALP_OLD + EXTRA), sampling rate, labels."""
    with np.load(path, allow_pickle=False) as z:
        missing = {"eeg", "sr", "channels"} - set(z.files)
        if missing:
            raise ConversionError(f"{path.name}: missing arrays {sorted(missing)}")
        names = [str(c) for c in z["channels"]]
        fs_raw = float(z["sr"])
        eeg = z["eeg"]
    if abs(fs_raw - round(fs_raw)) > 1e-9:
        raise ConversionError(f"{path.name}: non-integer sampling rate {fs_raw}")
    want = list(SCALP_OLD + EXTRA)
    absent = [c for c in want if c not in names]
    if absent:
        raise ConversionError(f"{path.name}: channels not found: {absent}")
    idx = [names.index(c) for c in want]
    x = np.asarray(eeg[idx], dtype=np.float32) * np.float32(VOLT_TO_UV)
    if not np.all(np.isfinite(x)):
        raise ConversionError(f"{path.name}: non-finite samples")
    return x, int(round(fs_raw)), want


# --------------------------------------------------------------------------------------------
# synthetic fields
# --------------------------------------------------------------------------------------------
def synthetic_fields(patient_ids: list[str], seed: int, modern_fraction: float) -> pd.DataFrame:
    """Per patient: CPC (some blank), day, header start time, naming style. Seeded and independent of
    the signal, so outcome-group differences in this data are false positives by construction."""
    rng = np.random.default_rng(seed)
    n = len(patient_ids)
    cpc = rng.choice(CPC_LEVELS, size=n, p=CPC_PROBS).astype(object)
    cpc[rng.random(n) < CPC_BLANK_FRACTION] = ""
    day = rng.choice(DAY_LEVELS, size=n, p=DAY_PROBS)
    start = rng.integers(0, 24 * 3600, size=n)
    modern = rng.random(n) < modern_fraction
    return pd.DataFrame(
        {"patient_id": patient_ids, "cpc": cpc, "day": day, "start_s": start, "modern": modern}
    )


def hhmmss(seconds: int) -> str:
    s = int(seconds) % (24 * 3600)
    return f"{s // 3600:02d}.{(s % 3600) // 60:02d}.{s % 60:02d}"


# --------------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------------
def collect_sources(dirs: list[Path]) -> pd.DataFrame:
    frames = []
    for d in dirs:
        meta = d / "metadata.csv"
        if not meta.is_file():
            raise ConversionError(f"no metadata.csv in {d}")
        df = pd.read_csv(meta, dtype={"patient_id": str})
        need = {"patient_id", "file", "sex"}
        if need - set(df.columns):
            raise ConversionError(f"{meta}: missing columns {sorted(need - set(df.columns))}")
        # the 'file' column holds paths from the machine that made the set; resolve by name here
        df["npz_path"] = [d / Path(str(f).replace("\\", "/")).name for f in df["file"]]
        df["source"] = d.name
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    if out["patient_id"].duplicated().any():
        raise ConversionError("patient_id repeated across source folders")
    return out.sort_values("patient_id", kind="stable").reset_index(drop=True)


def convert(
    sources: list[Path],
    out: Path,
    *,
    max_minutes: float = 30.0,
    files_per_patient: int = 1,
    limit: int | None = None,
    seed: int = 20261126,
    modern_fraction: float = 0.3,
    overwrite: bool = False,
) -> pd.DataFrame:
    src = collect_sources(sources)
    if limit is not None:
        src = src.head(limit).reset_index(drop=True)
    synth = synthetic_fields(list(src["patient_id"]), seed, modern_fraction).set_index("patient_id")
    (out / "edf").mkdir(parents=True, exist_ok=True)
    (out / "json").mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    counts = {"patients": 0, "recordings": 0, "skipped_existing": 0, "missing_npz": 0, "failed": 0}
    for k, r in src.iterrows():
        pid = str(r["patient_id"])
        s = synth.loc[pid]
        pkey = "NPZ" + pid.replace("patient_", "")
        path = Path(r["npz_path"])
        if not path.is_file():
            counts["missing_npz"] += 1
            print(f"[{k + 1}/{len(src)}] {pid}: npz not found, skipped", file=sys.stderr)
            continue
        recs = [f"{pkey}_{j}" for j in range(files_per_patient)]
        done = all(
            (out / "edf" / f"{rec}.edf").is_file() and (out / "json" / f"{rec}.json").is_file()
            for rec in recs
        )
        if done and not overwrite:
            counts["skipped_existing"] += 1
            chans_json = [json.loads((out / "json" / f"{rec}.json").read_text()) for rec in recs]
            durations = [
                c["channels"][0]["sample_count"] / c["channels"][0]["sampling_rate_hz"]
                for c in chans_json
            ]
        else:
            try:
                x, fs, labels = read_npz(path)
            except (ConversionError, OSError, ValueError) as e:
                counts["failed"] += 1
                print(f"[{k + 1}/{len(src)}] {pid}: {e}", file=sys.stderr)
                continue
            n = x.shape[1] // fs * fs  # whole seconds
            if max_minutes and max_minutes > 0:
                n = min(n, int(max_minutes * 60) * fs)
            x = x[:, :n]
            if s["modern"]:
                labels = [MODERN.get(lab, lab) for lab in labels]
            bounds = np.linspace(0, n // fs, files_per_patient + 1).round().astype(int) * fs
            durations = []
            for j, rec in enumerate(recs):
                seg = x[:, bounds[j] : bounds[j + 1]]
                start = hhmmss(int(s["start_s"]) + bounds[j] // fs)
                chans = write_edf(out / "edf" / f"{rec}.edf", labels, seg, fs, start)
                n_rec = seg.shape[1] // fs
                (out / "json" / f"{rec}.json").write_text(
                    json.dumps(sidecar(chans, n_rec, fs), indent=1)
                )
                durations.append(float(n_rec))
            print(f"[{k + 1}/{len(src)}] {pid}: {len(recs)} EDF, {sum(durations) / 60:.1f} min")
        counts["patients"] += 1
        for j, rec in enumerate(recs):
            counts["recordings"] += 1
            rows.append(
                {
                    "edf_file": f"edf/{rec}.edf",
                    "json_file": f"json/{rec}.json",
                    "recording_key": rec,
                    "patient_key": pkey,
                    "edf_sequence": j,
                    "sex": str(r["sex"]),
                    "cpc_discharge": s["cpc"],
                    "days_from_arrest": int(s["day"]),
                    "recording_duration_seconds": durations[j],
                    "dev_source": r["source"],
                    "dev_age": r.get("age"),
                    "dev_n_seizures": r.get("n_seizures"),
                    "dev_modern_names": bool(s["modern"]),
                }
            )
    meta = pd.DataFrame(rows)
    meta.to_csv(out / "metadata.csv", index=False)
    (out / "conversion.json").write_text(
        json.dumps(
            {
                "purpose": "development test data; CPC, days and start times are synthetic",
                "sources": [str(p) for p in sources],
                "max_minutes": max_minutes,
                "files_per_patient": files_per_patient,
                "seed": seed,
                "modern_fraction": modern_fraction,
                "counts": counts,
            },
            indent=1,
        )
    )
    print(json.dumps(counts))
    return meta


LOCAL_CONFIG_TEMPLATE = """\
# Local config for the npz TEST data (git-ignored: configs/local*.yaml). Written by
# scripts/npz_to_viking_layout.py. Outputs go to separate npz_test folders so they never mix with
# real-data runs (and the Stage 0 split lock is separate).
"""


def write_local_config(default_yaml: Path, target: Path, metadata_csv: Path) -> None:
    """Copy default.yaml with dataset.metadata_csv set and the output folders moved to npz_test/.

    Edits the text line by line (no yaml package needed), so comments and order are kept. Each
    edited key must appear exactly once, else the copy is refused.
    """
    if target.parent.resolve() != default_yaml.parent.resolve():
        raise ConversionError(
            "the local config must sit next to default.yaml (decisions.yaml is read from there)"
        )
    lines = default_yaml.read_text(encoding="utf-8").splitlines()
    csv = metadata_csv.resolve().as_posix()
    edits = {
        "metadata_csv": lambda v: f'"{csv}"',
        "interim_dir": lambda v: f"{v}/npz_test",
        "processed_dir": lambda v: f"{v}/npz_test",
        "results_dir": lambda v: f"{v}/npz_test",
    }
    for key, change in edits.items():
        pattern = re.compile(rf"^(\s+{key}:\s*)([^#\s]+)(\s*(?:#.*)?)$")
        hits = [i for i, line in enumerate(lines) if pattern.match(line)]
        if len(hits) != 1:
            raise ConversionError(f"default.yaml: expected one '{key}:' line, found {len(hits)}")
        m = pattern.match(lines[hits[0]])
        assert m is not None
        lines[hits[0]] = m.group(1) + change(m.group(2)) + m.group(3)
    target.write_text(LOCAL_CONFIG_TEMPLATE + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {target}")


def _inside(path: Path, root: Path) -> bool:
    """path is root or below it (Path.is_relative_to needs Python 3.9)."""
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "sources", nargs="+", type=Path, help="folders with metadata.csv + patient_*.npz"
    )
    p.add_argument(
        "--out", type=Path, required=True, help="output dataset folder (outside the repo)"
    )
    p.add_argument("--max-minutes", type=float, default=30.0,
                   help="keep the first N minutes per patient (0 = all; the real median is ~20 min)")  # fmt: skip
    p.add_argument(
        "--files-per-patient", type=int, default=1, help="cut each recording into this many EDFs"
    )
    p.add_argument("--limit", type=int, default=None, help="convert only the first N patients")
    p.add_argument("--seed", type=int, default=20261126)
    p.add_argument(
        "--modern-fraction",
        type=float,
        default=0.3,
        help="share of patients with T7/T8/P7/P8 labels",
    )
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--write-config", type=Path, default=None,
                   help="also write a local pipeline config, e.g. configs/local_npz.yaml")  # fmt: skip
    a = p.parse_args(argv)
    if a.files_per_patient < 1:
        p.error("--files-per-patient must be >= 1")
    repo = Path(__file__).resolve().parents[1]
    if _inside(a.out.resolve(), repo):
        p.error("--out must be outside the repository")
    convert(
        a.sources,
        a.out,
        max_minutes=a.max_minutes,
        files_per_patient=a.files_per_patient,
        limit=a.limit,
        seed=a.seed,
        modern_fraction=a.modern_fraction,
        overwrite=a.overwrite,
    )
    if a.write_config is not None:
        write_local_config(
            repo / "configs" / "default.yaml", a.write_config, a.out / "metadata.csv"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
