"""Where every artifact lives on disk. One place, so stages never hard-code paths."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from eegtda.config import Config

_SAFE = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,99}")


def file_id(key: str) -> str:
    """An ID as a file name. Keys with other characters (/ : space ...) get "_" and a short hash, so
    that two keys never share a file."""
    if _SAFE.fullmatch(key) and not key.endswith("."):
        return key
    return re.sub(r"[^A-Za-z0-9_-]", "_", key)[:60] + "-" + hashlib.sha1(key.encode()).hexdigest()[:10]


@dataclass(frozen=True)
class Paths:
    root: Path
    interim: Path
    processed: Path
    results: Path

    @classmethod
    def from_config(cls, cfg: Config) -> Paths:
        r = cfg.root
        return cls(
            root=r,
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

    # --- Per-patient artifacts --------------------------------------------------------------
    def harmonized(self, recording_id: str) -> Path:  # Stage 1: (19, T) float32 uV, memory-mappable
        return self.interim / "harmonized" / f"{file_id(recording_id)}.npy"

    def harmonized_meta(self, recording_id: str) -> Path:  # Stage 1: provenance + filter settings
        return self.harmonized(recording_id).with_suffix(".json")

    def harmonized_skip(self, recording_id: str) -> Path:  # Stage 1: why a selected file was not cleaned
        return self.harmonized(recording_id).with_suffix(".skipped.json")

    def harmonized_qc(self, recording_id: str) -> Path:  # Stage 1: per-5 s flat-channel and mains series
        return self.harmonized(recording_id).with_suffix(".qc.npz")

    def windows(self, pid: str) -> Path:  # Stage 2/3: window table (+ benchmark columns)
        return self.interim / "windows" / f"{file_id(pid)}.parquet"

    def connectivity(self, pid: str) -> Path:  # Stage 3: Z (n_windows x 171) + window_ids
        return self.interim / "connectivity" / f"{file_id(pid)}.npz"

    def topology(self, pid: str) -> Path:  # Stage 4: landscapes + Betti curves (mean over subsamples)
        return self.processed / "topology" / f"{file_id(pid)}.npz"
