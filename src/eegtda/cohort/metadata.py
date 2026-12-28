"""Stage 0 ingestion: metadata.csv + per-EDF JSON sidecars -> canonical tables.

Input (see docs/dataset.md):
  metadata.csv  one row per EDF: edf_file, json_file, recording_key, patient_key, edf_sequence,
                sex, cpc_discharge, days_from_arrest, <edf duration>, recording_duration_seconds
  <json_file>   {"channels": [{label, physical_dimension, physical_min/max, digital_min/max,
                sample_count, samples_per_data_record, sampling_rate_hz}, ...]}

Analysis set: a recording is `analysed` if its days_from_arrest is in
cohort.analysis_days (days 1-2), it has all 19 scalp channels, and it is not a copy of another file.
A copy has the same patient, day, layout, length and EDF header start time as an earlier file
(by file_order); only the header's time of day is read, never the date. Files that match on
everything but have no readable start time are flagged `possible_duplicate` and kept. A patient is
`eligible` with at least one analysed recording; Stages 1-3 only ever see analysed recordings.

Output (outcome-linked data is kept in its own table, readable only outside outcome-blind stages):
  recordings.parquet  one row per EDF (schemas.RECORDING_COLUMNS)           outcome-blind
  patients.parquet    one row per patient (schemas.PATIENT_COLUMNS)         outcome-blind
  outcomes.parquet    patient_id, cpc (CPC at discharge)                    outcome-linked

Problems in single rows do not stop the run: a recording with an empty key, a missing
EDF/JSON file or an unreadable sidecar is left out; a row without a numeric edf_sequence is ordered
last within its day; a patient whose rows disagree on CPC or sex gets that value set to missing.
All are counted in the summary. If more than cohort.max_problem_share (5 %) of the rows (patients,
for the conflicts) are affected, Stage 0 stops: then the paths or columns are probably wrong.

Error messages report counts and row numbers only, never keys, IDs or file names.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, cast

import pandas as pd

from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.preprocessing.channels import map_channel_names, missing_channels, unit_scale_to_uv
from eegtda.preprocessing.edf import EdfError, EdfFile
from eegtda.schemas import OUTCOME_COLUMNS, PATIENT_COLUMNS, RECORDING_COLUMNS
from eegtda.utils.compat import zip_strict
from eegtda.utils.logging import get_logger
from eegtda.utils.outcome_guard import assert_outcome_access_allowed

log = get_logger("cohort.metadata")

CANONICAL_COLUMNS = (
    "edf_file",
    "json_file",
    "recording_key",
    "patient_key",
    "edf_sequence",
    "sex",
    "cpc",
    "days_from_arrest",
    "edf_duration_s",
    "recording_duration_s",
)

REQUIRED_KEYS = ("recording_key", "patient_key", "edf_file", "json_file")
NO_SEQUENCE = 999_999  # edf_sequence of a row that has none: last within its day
_CPC_PATTERN = r"(?i)^\s*(?:cpc\s*)?([1-5])(?:\.0+)?\s*$"

# Canonical columns metadata.csv may lack (the real file has no EDF-duration column): the value is
# then derived from the JSON sidecar.
OPTIONAL_COLUMNS = frozenset({"edf_duration_s"})
# Sidecars sometimes list the EDF+ annotation channel and sometimes not; it is not a signal.
ANNOTATION_LABELS = frozenset({"edf annotations"})


class MetadataError(ValueError):
    """metadata.csv or a JSON sidecar does not look as expected."""


# --------------------------------------------------------------------------------------------
# metadata.csv
# --------------------------------------------------------------------------------------------
def parse_cpc(values: pd.Series) -> pd.Series:
    """'1', '2.0', 'CPC 3' -> 1.0-5.0; anything else (blank, 0, 6, '1.5', text) -> NaN."""
    extracted = values.astype("string").str.extract(_CPC_PATTERN)[0]
    return pd.to_numeric(extracted, errors="coerce").astype("float64")


def read_metadata(cfg: Config) -> pd.DataFrame:
    """Read metadata.csv with canonical column names and validated, typed columns.

    Contains CPC, so it is outcome-linked: refuses to run inside an outcome-blind stage.
    """
    assert_outcome_access_allowed("metadata.csv (contains CPC)")
    if not cfg.dataset.metadata_csv:
        raise MetadataError("Set dataset.metadata_csv in the config (path to metadata.csv).")
    columns = cfg.dataset.columns
    unknown = set(columns) - set(CANONICAL_COLUMNS)
    if unknown:
        raise MetadataError(f"dataset.columns has unknown canonical names: {sorted(unknown)}")
    absent_cfg = set(CANONICAL_COLUMNS) - set(columns)
    if absent_cfg:
        raise MetadataError(f"dataset.columns is missing canonical names: {sorted(absent_cfg)}")

    raw = _read_csv(Path(cfg.dataset.metadata_csv))
    n_rows, n_unused = len(raw), len(set(raw.columns) - set(columns.values()))
    used = [h for h in columns.values() if h in raw.columns]
    missing = [h for canon, h in columns.items() if h not in raw.columns and canon not in OPTIONAL_COLUMNS]
    if missing:
        raise MetadataError(f"Column header(s) not found in metadata.csv: {missing}")
    for canon in OPTIONAL_COLUMNS:
        if columns[canon] not in raw.columns:
            log.info("metadata.csv has no %r column; %s will come from the JSON sidecars", columns[canon], canon)
            raw[columns[canon]] = float("nan")

    df = raw.rename(columns={actual: canon for canon, actual in columns.items()})[list(CANONICAL_COLUMNS)].copy()

    for key in REQUIRED_KEYS:
        df[key] = df[key].astype("string").str.strip()
    empty = pd.concat([df[k].isna() | (df[k] == "") for k in REQUIRED_KEYS], axis=1).fillna(True).any(axis=1)
    _tolerate(cfg, int(empty.sum()), len(df), "row(s) have an empty key or file name; left out")
    df = df[~empty].reset_index(drop=True)
    df["sex"] = df["sex"].astype("string").str.strip()
    for num in ("edf_sequence", "days_from_arrest", "edf_duration_s", "recording_duration_s"):
        df[num] = pd.to_numeric(df[num], errors="coerce")
    n_unparseable = int(df["cpc"].notna().sum() - parse_cpc(df["cpc"]).notna().sum())
    df["cpc"] = parse_cpc(df["cpc"])
    if n_unparseable:
        log.warning("%d non-empty CPC value(s) could not be parsed as 1-5 and were set to missing", n_unparseable)

    df = _resolve_conflicts(cfg, df)
    df.attrs.update(n_rows=n_rows, n_columns_unused=n_unused, columns_used=used)
    return df


def unique_recording_ids(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Make `recording_key` usable as a unique recording id.

    The real file has repeated recording_key values and repeated (patient, edf_sequence) pairs, so
    neither is a key. Rows that are exact duplicates of an earlier row are dropped (counted).
    Remaining repeated keys get the EDF file stem appended, then a running number if still
    ambiguous. Returns the table and counts (no identifiers).
    """
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_exact = n0 - len(df)
    key = df["recording_key"].copy()
    repeated = key.duplicated(keep=False)
    n_repeated = int(repeated.sum())
    if n_repeated:
        stem = df["edf_file"].map(lambda v: Path(str(v)).stem)
        key = key.where(~repeated, key + "." + stem)
        still = key.duplicated(keep=False)
        if still.any():
            n = key.groupby(key).cumcount().astype(str)
            key = key.where(~still, key + "." + n)
    out = df.assign(recording_key=key)
    assert not out["recording_key"].duplicated().any()
    return out, {"n_exact_duplicate_rows_dropped": n_exact, "n_rows_with_repeated_recording_key": n_repeated}


def order_recordings(df: pd.DataFrame) -> pd.DataFrame:
    """Add `file_order` (0-based within patient) and `order_ambiguous`.

    edf_sequence is not unique within a patient in the real data (1526 repeats in 2799 rows), but
    days_from_arrest agrees with the EDF header dates for 1534 of 1541 consecutive pairs, so the
    order is (days_from_arrest, edf_sequence, recording_key). Files that tie on the first two keys
    are flagged: their relative order is arbitrary but deterministic.
    """
    df = df.sort_values(["patient_key", "days_from_arrest", "edf_sequence", "recording_key"], kind="stable")
    df = df.reset_index(drop=True)
    df["file_order"] = df.groupby("patient_key").cumcount()
    df["order_ambiguous"] = df.duplicated(["patient_key", "days_from_arrest", "edf_sequence"], keep=False)
    return df


def _tolerate(cfg: Config, n: int, total: int, what: str) -> None:
    """Warn about n problems, or stop if they are more than cohort.max_problem_share of the total."""
    if n == 0:
        return
    if n > float(cfg.cohort.max_problem_share) * total:
        raise MetadataError(f"{n} of {total} {what}: more than cohort.max_problem_share allows; check "
                            "dataset.metadata_csv, dataset.columns and the file locations")  # fmt: skip
    log.warning("Stage 0: %s %s", "<5" if n < 5 else n, what)


def _resolve_conflicts(cfg: Config, df: pd.DataFrame) -> pd.DataFrame:
    bad = df["edf_sequence"].isna()
    _tolerate(cfg, int(bad.sum()), len(df), "row(s) have no numeric edf_sequence; ordered last in their day")
    df.loc[bad, "edf_sequence"] = NO_SEQUENCE
    for col in ("cpc", "sex"):
        conflict = df.groupby("patient_key")[col].transform(lambda s: s.nunique(dropna=True) > 1).astype(bool)
        n = int(df.loc[conflict, "patient_key"].nunique())
        _tolerate(cfg, n, df["patient_key"].nunique(), f"patient(s) have conflicting {col} values; set to missing")
        df.loc[conflict, col] = float("nan") if col == "cpc" else pd.NA
    return df


# --------------------------------------------------------------------------------------------
# JSON sidecars
# --------------------------------------------------------------------------------------------
def read_channels(json_path: Path) -> list[dict[str, Any]]:
    raw = Path(json_path).read_bytes()
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except UnicodeDecodeError:  # e.g. a Latin-1 micro sign in the unit
        data = json.loads(raw.decode("latin-1"))
    channels = data.get("channels") if isinstance(data, dict) else None
    if not isinstance(channels, list) or not channels:
        raise MetadataError("JSON sidecar has no non-empty 'channels' list")
    return channels


def layout_features(channels: list[dict[str, Any]], aliases: dict[str, str]) -> dict[str, Any]:
    """Per-recording channel-layout summary (see schemas.RECORDING_COLUMNS). The EDF+ annotation
    channel is ignored, so the same hardware gets one layout id whether or not the sidecar lists it."""
    channels = [c for c in channels if str(c.get("label", "")).strip().casefold() not in ANNOTATION_LABELS]
    labels = [str(c.get("label", "")) for c in channels]
    fs = [float(c.get("sampling_rate_hz", math.nan)) for c in channels]
    counts = [float(c.get("sample_count", math.nan)) for c in channels]
    durations = [n / f for n, f in zip_strict(counts, fs) if f and f > 0 and n == n]

    issue = ""
    try:
        mapping = map_channel_names(labels, aliases)
    except ValueError:
        mapping, issue = {}, "duplicate_channel_mapping"
    eeg = [i for i, lab in enumerate(labels) if lab in mapping]
    eeg_fs = {fs[i] for i in eeg}
    units = {str(channels[i].get("physical_dimension", "")).strip() for i in eeg}
    signature = "|".join(f"{lab}@{f:g}" for lab, f in zip_strict(labels, fs))
    return {
        "json_duration_s": max(durations) if durations else math.nan,
        "n_channels": len(channels),
        "layout_id": hashlib.sha1(signature.encode()).hexdigest()[:8],
        "eeg_complete": not missing_channels(mapping),
        "eeg_fs_hz": next(iter(eeg_fs)) if len(eeg_fs) == 1 else math.nan,
        "eeg_unit": next(iter(units)) if len(units) == 1 else ("mixed" if units else ""),
        "eeg_unit_scale_to_uv": unit_scale_to_uv(next(iter(units))) if len(units) == 1 else math.nan,
        "layout_issue": issue,
    }


class _PathResolver:
    """Resolve edf_file / json_file entries: relative to the data folder (dataset.data_dir, else the
    folder of metadata.csv), else by file name anywhere below it. If several files have that name, the
    one sharing the most parent folders with the entry is taken; a tie is `ambiguous` and counts as not
    found, because guessing could give a patient someone else's recording."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.ambiguous = 0
        self._index: dict[str, list[Path]] | None = None

    def __call__(self, value: str) -> Path | None:
        p = Path(value.strip().replace("\\", "/"))  # Windows separators also when run on Linux
        candidate = p if p.is_absolute() else self.root / p
        if candidate.is_file():
            return candidate
        if self._index is None:
            self._index = {}
            for f in self.root.rglob("*"):
                if f.suffix.casefold() in (".edf", ".json") and f.is_file():
                    self._index.setdefault(f.name.casefold(), []).append(f)
        hits = self._index.get(p.name.casefold(), [])
        if len(hits) < 2:
            return hits[0] if hits else None
        want = [x.casefold() for x in p.parts[:-1]][::-1]

        def shared(f: Path) -> int:
            n = 0
            for a, b in zip(want, [x.casefold() for x in f.parts[:-1]][::-1]):
                if a != b:
                    break
                n += 1
            return n

        score = [shared(f) for f in hits]
        if score.count(max(score)) > 1:
            self.ambiguous += 1
            return None
        return hits[score.index(max(score))]


def data_root(cfg: Config) -> Path:
    assert cfg.dataset.metadata_csv is not None
    return Path(cfg.dataset.data_dir) if cfg.dataset.data_dir else Path(cfg.dataset.metadata_csv).parent


def _read_csv(path: Path) -> pd.DataFrame:
    """metadata.csv as text; UTF-8 or Latin-1, comma or semicolon."""
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(path, dtype=str, encoding=enc)
            if df.shape[1] == 1 and ";" in str(df.columns[0]):
                df = pd.read_csv(path, dtype=str, encoding=enc, sep=";")
            return df.rename(columns=lambda c: str(c).strip())
        except UnicodeDecodeError:
            continue
    raise MetadataError("metadata.csv is neither UTF-8 nor Latin-1")


# --------------------------------------------------------------------------------------------
# Analysis set: days, duplicates, contiguity
# --------------------------------------------------------------------------------------------
def header_start_s(edf_path: str | Path) -> float:
    """EDF header start time of day in seconds; NaN if the header cannot be read."""
    try:
        return float(EdfFile(edf_path).start_time_of_day_s)
    except (EdfError, OSError, ValueError):
        return math.nan


def mark_analysis_set(
    rec: pd.DataFrame, analysis_days: list[int]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Add in_analysis_days, duplicate_of, possible_duplicate, gap_from_previous_s and analysed.

    `rec` needs header_start_s, json_duration_s, layout_id, eeg_complete, days_from_arrest and
    file_order. Duplicates are only looked for among complete-layout files on analysis days (the
    others are not analysed anyway). Returns the table and counts (no identifiers).
    """
    rec = rec.sort_values(["patient_id", "file_order"]).reset_index(drop=True).copy()
    days = {int(d) for d in analysis_days}
    rec["in_analysis_days"] = (
        rec["days_from_arrest"].map(lambda d: d == d and int(d) in days).astype(bool)
    )
    candidate = rec["in_analysis_days"] & rec["eeg_complete"].astype(bool)
    length = rec["json_duration_s"].round(3)
    key = ["patient_id", "days_from_arrest", "layout_id", "_length"]
    work = rec.assign(_length=length)

    rec["duplicate_of"] = ""
    known = candidate & rec["header_start_s"].notna()
    for _, grp in work[known].groupby(key + ["header_start_s"], sort=False):
        if len(grp) > 1:
            first = str(grp["recording_id"].iloc[0])  # rows are in file_order
            rec.loc[grp.index[1:], "duplicate_of"] = first
    same = work[candidate].groupby(key)["recording_id"].transform("size") > 1
    unknown_start = rec.loc[candidate, "header_start_s"].isna()
    rec["possible_duplicate"] = False
    rec.loc[same[same & unknown_start].index, "possible_duplicate"] = True

    rec["analysed"] = candidate & (rec["duplicate_of"] == "")
    rec["gap_from_previous_s"] = math.nan
    an = rec[rec["analysed"]]
    for _, grp in an.groupby("patient_id", sort=False):
        prev = None
        for idx, row in grp.iterrows():
            if prev is not None and row["days_from_arrest"] == prev["days_from_arrest"]:
                end = prev["header_start_s"] + prev["edf_duration_s"]
                rec.loc[idx, "gap_from_previous_s"] = row["header_start_s"] - end
            prev = row
    counts = {
        "n_recordings_outside_analysis_days": int((~rec["in_analysis_days"]).sum()),
        "n_recordings_incomplete_on_analysis_days": int(
            (rec["in_analysis_days"] & ~rec["eeg_complete"].astype(bool)).sum()
        ),
        "n_duplicate_copies_dropped": int((rec["duplicate_of"] != "").sum()),
        "n_possible_duplicates_kept": int(rec["possible_duplicate"].sum()),
        "n_recordings_without_header_time": int(rec["header_start_s"].isna().sum()),
        "n_recordings_analysed": int(rec["analysed"].sum()),
    }
    return rec, counts


def _unused_labels(channels: list[dict[str, Any]], aliases: dict[str, str], known: set[str]) -> set[str]:
    """Channels of one file that are not scalp electrodes: the known names, the rest as "other"."""
    labels = {str(c.get("label", "")).strip() for c in channels}
    try:
        labels -= set(map_channel_names(labels, aliases))
    except ValueError:
        return set()
    return {x.casefold() if x.casefold() in known else "other channels" for x in labels}


# --------------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------------
def build_patient_tables(cfg: Config) -> dict[str, int]:
    """Write recordings / patients / outcomes tables. Returns summary counts (no identifiers)."""
    meta = read_metadata(cfg)
    facts = dict(meta.attrs)
    meta.attrs.clear()
    assert cfg.dataset.metadata_csv is not None  # validated by read_metadata
    meta, dup_counts = unique_recording_ids(meta)
    meta = order_recordings(meta)
    n_dup_seq = int(meta.duplicated(["patient_key", "edf_sequence"]).sum())
    if n_dup_seq or any(dup_counts.values()):
        log.warning(
            "metadata.csv: %d repeated (patient, edf_sequence) pair(s); %s", n_dup_seq, dup_counts
        )
    resolve = _PathResolver(data_root(cfg))
    known = {str(x).casefold() for x in cfg.dataset.non_eeg_labels} | ANNOTATION_LABELS
    unused: Counter[str] = Counter()

    rows, unresolved, bad_json = [], 0, 0
    for r in meta.itertuples(index=False):
        edf, js = resolve(str(r.edf_file)), resolve(str(r.json_file))
        if edf is None or js is None:
            unresolved += 1
            continue
        try:
            channels = read_channels(js)
            feats = layout_features(channels, cfg.dataset.channel_aliases)
        except (MetadataError, ValueError, TypeError, AttributeError, OSError):  # ValueError: bad JSON or text
            bad_json += 1
            continue
        unused.update(_unused_labels(channels, cfg.dataset.channel_aliases, known))
        rows.append(
            {
                "recording_id": r.recording_key,
                "patient_id": r.patient_key,
                "edf_path": str(edf),
                "json_path": str(js),
                "edf_sequence": int(cast("float", r.edf_sequence)),
                "file_order": int(r.file_order),
                "order_ambiguous": bool(r.order_ambiguous),
                "days_from_arrest": r.days_from_arrest,
                "edf_duration_s": r.edf_duration_s,
                "recording_duration_s": r.recording_duration_s,
                "header_start_s": header_start_s(edf),
                **feats,
            }
        )
    n_patients = pd.DataFrame(rows, columns=["edf_path", "patient_id"]).groupby("edf_path")["patient_id"].nunique()
    shared = set(n_patients.index[n_patients > 1])  # one file, several patients: nobody can tell whose it is
    n_shared = sum(r["edf_path"] in shared for r in rows)
    rows = [r for r in rows if r["edf_path"] not in shared]
    _tolerate(cfg, unresolved + bad_json + n_shared, len(meta),
              "recording(s) with a missing EDF/JSON file, an unreadable JSON sidecar or an EDF listed for several patients; left out")  # fmt: skip

    recordings = pd.DataFrame(rows)
    recordings["edf_duration_s"] = recordings["edf_duration_s"].fillna(recordings["json_duration_s"])
    # files of one day: by start time where the EDF header has it, else by the order in the metadata
    start = recordings["header_start_s"].where(recordings["order_ambiguous"])
    recordings = recordings.assign(_s=start).sort_values(["patient_id", "days_from_arrest", "edf_sequence", "_s", "file_order"], kind="stable")
    recordings["file_order"] = recordings.groupby("patient_id").cumcount()
    recordings = recordings.drop(columns="_s")
    recordings, set_counts = mark_analysis_set(recordings, cfg.cohort.analysis_days)
    recordings = recordings[list(RECORDING_COLUMNS)].sort_values(["patient_id", "file_order"]).reset_index(drop=True)
    g = recordings.groupby("patient_id")
    analysed = recordings[recordings["analysed"]].groupby("patient_id")
    sex = meta.groupby("patient_key")["sex"].first()
    patients = pd.DataFrame(
        {
            "sex": sex,
            "n_recordings": g.size(),
            "n_analysed_recordings": analysed.size(),
            "analysed_h": analysed["edf_duration_s"].sum() / 3600.0,
            "first_day_from_arrest": g["days_from_arrest"].min(),
            "last_day_from_arrest": g["days_from_arrest"].max(),
            "total_edf_h": g["edf_duration_s"].sum() / 3600.0,
            "total_recording_h": g["recording_duration_s"].sum() / 3600.0,
        }
    )
    patients.index.name = "patient_id"
    patients["n_analysed_recordings"] = patients["n_analysed_recordings"].fillna(0).astype(int)
    patients["analysed_h"] = patients["analysed_h"].fillna(0.0)
    patients["n_recordings"] = patients["n_recordings"].fillna(0).astype(int)  # every file was left out
    patients["eligible"] = patients["n_analysed_recordings"] > 0
    patients = patients.reset_index()[list(PATIENT_COLUMNS)]
    outcomes = (
        meta.groupby("patient_key")["cpc"].first().rename_axis("patient_id").reset_index()[list(OUTCOME_COLUMNS)]
    )

    paths = Paths.from_config(cfg)
    paths.cohort_dir.mkdir(parents=True, exist_ok=True)
    recordings.to_parquet(paths.recordings_table, index=False)
    patients.to_parquet(paths.patients_table, index=False)
    outcomes.to_parquet(paths.outcomes_table, index=False)

    summary = {
        "n_patients": len(patients),
        "n_recordings": len(recordings),
        "n_recordings_left_out": unresolved + bad_json + n_shared,
        "n_cpc_missing": int(outcomes["cpc"].isna().sum()),
        "n_recordings_eeg_incomplete": int((~recordings["eeg_complete"]).sum()),
        "n_recordings_non_uv_or_unknown_unit": int((recordings["eeg_unit_scale_to_uv"] != 1.0).sum()),
        "n_layouts": int(recordings["layout_id"].nunique()),
        "n_repeated_edf_sequence": n_dup_seq,
        "n_order_ambiguous": int(recordings["order_ambiguous"].sum()),
        **dup_counts,
        **set_counts,
        "n_patients_eligible": int(patients["eligible"].sum()),
    }
    log.info("Stage 0 ingestion: %s", summary)
    extra = {**facts, "n_files_not_found": unresolved, "n_json_unreadable": bad_json, "n_edf_of_several_patients": n_shared,
             "unused_channels": dict(sorted(unused.items(), key=lambda kv: -kv[1]))}  # fmt: skip
    (paths.cohort_dir / "summary.json").write_text(json.dumps({**summary, **extra}, indent=1), encoding="utf-8")
    return summary


def _read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found; run Stage 0 first.")
    return pd.read_parquet(path)


def load_patients(cfg: Config) -> pd.DataFrame:
    """Covariate table (outcome-blind). Safe to call anywhere."""
    return _read_table(Paths.from_config(cfg).patients_table)


def eligible_ids(cfg: Config) -> list[str]:
    """Every patient with an analysed recording; in a test run (`limit`) some, spread over the list."""
    p = load_patients(cfg)
    ids = sorted(p.loc[p["eligible"].astype(bool), "patient_id"])
    if cfg.limit and cfg.limit < len(ids):
        ids = [ids[i * len(ids) // cfg.limit] for i in range(cfg.limit)]
    return ids


def load_outcomes(cfg: Config) -> pd.DataFrame:
    """Outcome-linked table. Raises OutcomeAccessError inside outcome-blind stages."""
    assert_outcome_access_allowed("the outcome-linked table")
    return _read_table(Paths.from_config(cfg).outcomes_table)


def index_recordings(cfg: Config) -> pd.DataFrame:
    """One row per EDF (schemas.RECORDING_COLUMNS), outcome-blind."""
    return _read_table(Paths.from_config(cfg).recordings_table)
