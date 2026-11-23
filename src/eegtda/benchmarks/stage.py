"""Stage 9 entry point (per patient)."""

from __future__ import annotations

from eegtda.benchmarks.patient_level import build_patient_benchmarks
from eegtda.config import Config
from eegtda.paths import Paths


def run(cfg: Config, patient_id: str | None = None) -> None:
    assert patient_id is not None, "per-patient stage"
    row = build_patient_benchmarks(cfg, patient_id)
    out = Paths.from_config(cfg).patient_benchmarks(patient_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    row.to_parquet(out)
