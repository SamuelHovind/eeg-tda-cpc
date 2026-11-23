"""Coverage map: how much usable EEG exists per patient, per day from arrest.

Coverage is tied to outcome (awakening, death, withdrawal and transfer all end recordings), so it
is tabulated by CPC *before* fixing the minimum-coverage rule, and reported again after.
metadata.csv only carries days_from_arrest, so coverage is per day, not per clock-hour.
"""

from __future__ import annotations

import pandas as pd

from eegtda.cohort.metadata import index_recordings
from eegtda.config import Config
from eegtda.paths import Paths


def raw_coverage(cfg: Config) -> pd.DataFrame:
    """Recorded hours per patient per days_from_arrest, from recordings.parquet (pre-QC).

    Uses recording_duration_seconds, falling back to the EDF duration where it is missing.
    Outcome-blind; written to coverage.parquet.
    """
    rec = index_recordings(cfg)
    seconds = rec["recording_duration_s"].fillna(rec["edf_duration_s"])
    cov = (
        rec.assign(recorded_h=seconds / 3600.0)
        .groupby(["patient_id", "days_from_arrest"], as_index=False)
        .agg(recorded_h=("recorded_h", "sum"), n_recordings=("recording_id", "count"))
    )
    paths = Paths.from_config(cfg)
    paths.cohort_dir.mkdir(parents=True, exist_ok=True)
    cov.to_parquet(paths.coverage_table, index=False)
    return cov


def clean_coverage(cfg: Config) -> pd.DataFrame:
    """Valid-window counts per patient per day, from Stage 2 window tables."""
    raise NotImplementedError("Stage 2 output required")


def coverage_by_outcome(coverage: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    """Per (CPC, days_from_arrest): patients with data, and median/total recorded hours.
    Outcome-linked: reporting only (Stage 0), never an input to a blind stage."""
    merged = coverage.merge(outcomes, on="patient_id", how="left")
    return merged.groupby(["cpc", "days_from_arrest"], as_index=False, dropna=False).agg(
        n_patients=("patient_id", "nunique"),
        median_h_per_patient=("recorded_h", "median"),
        total_h=("recorded_h", "sum"),
    )


def exclusion_report(cfg: Config) -> pd.DataFrame:
    """Patients excluded by the locked min_coverage_rule, counted by CPC."""
    raise NotImplementedError("Stage 6 output required")
