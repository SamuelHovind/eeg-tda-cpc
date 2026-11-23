"""Stage 2 entry point (per patient): window table with QC flags and background class."""

from __future__ import annotations

from eegtda.config import Config
from eegtda.paths import Paths


def run(cfg: Config, patient_id: str | None = None) -> None:
    assert patient_id is not None, "per-patient stage"
    paths = Paths.from_config(cfg)
    # 1. for each recording of the patient (index_recordings, by edf_sequence): load Paths.harmonized(recording_id)
    # 2. windowing.make_window_table(...)
    # 3. per window: artifacts.detect_artifacts -> artifact_flags / is_valid;
    #                background.classify_background -> background_class
    # 4. write Paths.windows(patient_id) (schemas.WINDOW_COLUMNS, incl. recording_id so file boundaries stay visible)
    raise NotImplementedError(f"Stage 2 for {patient_id}; output -> {paths.windows(patient_id)}")
