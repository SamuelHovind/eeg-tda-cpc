"""Harmonize one patient's recordings. Lazy-imports MNE.

Deliberately NOT done here: per-patient z-scoring. dwPLI is already invariant to per-channel
amplitude scaling, and absolute voltage defines suppression and carries prognostic information.

Dataset notes (see docs/dataset.md): a patient has several EDF files (recordings.parquet,
ordered by edf_sequence). Time between files is only known at day resolution (days_from_arrest),
so each file is harmonized separately and file boundaries are treated as gaps downstream.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eegtda.config import Config


def apply_reference(raw: Any, scheme: str) -> Any:
    """Re-reference to `average` or `laplacian` (decision `reference`). The scalp channels only:
    A1/A2 are dropped from the connectivity input (they may be the recording reference)."""
    raise NotImplementedError("Stage 1")


def harmonize_patient(cfg: Config, patient_id: str) -> list[Path]:
    """For each recording of the patient (recordings.parquet, by edf_sequence):
    read EDF -> select/rename channels (channels.map_channel_names; require all 19 scalp channels)
    -> convert to uV (channels.unit_scale_to_uv) -> resample (anti-aliased) to
    cfg.preprocessing.target_sfreq_hz -> band-pass cfg.preprocessing.bandpass_hz -> mains notch
    -> re-reference. Writes Paths.harmonized(recording_id) for each."""
    raise NotImplementedError("Stage 1")
