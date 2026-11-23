"""Stage 7 entry point (per patient)."""

from __future__ import annotations

from eegtda.config import Config
from eegtda.paths import Paths


def run(cfg: Config, patient_id: str | None = None) -> None:
    assert patient_id is not None, "per-patient stage"
    paths = Paths.from_config(cfg)
    # 1. load Paths.connectivity(patient_id) (Z) and Paths.clouds(patient_id)
    # 2. persistence.patient_topology(cfg, Z, indices) -> landscapes + Betti curves (raw + normalized)
    # 3. repeat for the sensitivity variants (occupancy-equalized, continuous-only)
    # 4. save Paths.topology(patient_id)
    raise NotImplementedError(f"Stage 7 for {patient_id}; output -> {paths.topology(patient_id)}")
