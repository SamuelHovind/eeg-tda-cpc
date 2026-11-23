"""Stage 1 entry point (per patient)."""

from __future__ import annotations

from eegtda.config import Config
from eegtda.preprocessing.harmonize import harmonize_patient


def run(cfg: Config, patient_id: str | None = None) -> None:
    assert patient_id is not None, "per-patient stage"
    harmonize_patient(cfg, patient_id)
