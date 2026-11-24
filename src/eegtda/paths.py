"""Where every artifact lives on disk. One place, so stages never hard-code paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from eegtda.config import Config


@dataclass(frozen=True)
class Paths:
    root: Path
    raw: Path
    interim: Path
    processed: Path
    results: Path

    @classmethod
    def from_config(cls, cfg: Config) -> Paths:
        r = cfg.root
        return cls(
            root=r,
            raw=r / cfg.paths.raw_dir,
            interim=r / cfg.paths.interim_dir,
            processed=r / cfg.paths.processed_dir,
            results=r / cfg.paths.results_dir,
        )

    # --- Stage 0: cohort tables -------------------------------------------------------------
    @property
    def cohort_dir(self) -> Path:
        return self.interim / "cohort"

    @property
    def patients_table(self) -> Path:  # covariates only, outcome-blind
        return self.cohort_dir / "patients.parquet"

    @property
    def outcomes_table(self) -> Path:  # outcome-linked; guarded
        return self.cohort_dir / "outcomes.parquet"

    @property
    def recordings_table(self) -> Path:  # one row per EDF; outcome-blind
        return self.cohort_dir / "recordings.parquet"

    @property
    def coverage_table(self) -> Path:
        return self.cohort_dir / "coverage.parquet"

    @property
    def split_table(self) -> Path:  # patient_id, subset (discovery | confirmation | no_outcome)
        return self.cohort_dir / "split.parquet"

    @property
    def pilot_table(self) -> Path:  # patient_id of the outcome-blind pilot sample
        return self.cohort_dir / "pilot.parquet"

    # --- Per-patient artifacts --------------------------------------------------------------
    def harmonized(self, recording_id: str) -> Path:  # Stage 1: (19, T) float32 uV, memory-mappable
        return self.interim / "harmonized" / f"{recording_id}.npy"

    def harmonized_meta(self, recording_id: str) -> Path:  # Stage 1: provenance + filter settings
        return self.harmonized(recording_id).with_suffix(".json")

    def harmonized_qc(self, recording_id: str) -> Path:  # Stage 1: per-5 s flat-channel and mains series
        return self.harmonized(recording_id).with_suffix(".qc.npz")

    def windows(self, pid: str) -> Path:  # Stage 2/3: window table (+ benchmark columns)
        return self.interim / "windows" / f"{pid}.parquet"

    def connectivity(self, pid: str) -> Path:  # Stage 3: Z (n_windows x 171) + window_ids
        return self.interim / "connectivity" / f"{pid}.npz"

    def clouds(self, pid: str) -> Path:  # Stage 6: subsample indices into Z
        return self.processed / "clouds" / f"{pid}.npz"

    def topology(self, pid: str) -> Path:  # Stage 7: landscapes + Betti curves (mean over subsamples)
        return self.processed / "topology" / f"{pid}.npz"

    def temporal(self, pid: str) -> Path:  # Stage 8: R_i(lag), summary scalar, comparators
        return self.processed / "temporal" / f"{pid}.parquet"

    def patient_benchmarks(self, pid: str) -> Path:  # Stage 9
        return self.processed / "benchmarks" / f"{pid}.parquet"

    # --- Aggregates and reports -------------------------------------------------------------
    @property
    def benchmarks_table(self) -> Path:
        return self.processed / "benchmarks.parquet"

    @property
    def pilot_dir(self) -> Path:  # Stages 4-5
        return self.results / "pilot"

    @property
    def validation_dir(self) -> Path:  # Stage 10
        return self.results / "validation"

    @property
    def stats_dir(self) -> Path:  # Stage 11
        return self.results / "stats"

    @property
    def confirmation_lock(self) -> Path:
        return self.stats_dir / "confirmation.lock"

    @property
    def interpretation_dir(self) -> Path:  # Stage 12
        return self.results / "interpretation"

    def ensure(self, *paths: Path) -> None:
        for p in paths:
            (p if p.suffix == "" else p.parent).mkdir(parents=True, exist_ok=True)
