"""Stage 6 entry point (per patient)."""

from __future__ import annotations

from eegtda.config import Config
from eegtda.paths import Paths


def run(cfg: Config, patient_id: str | None = None) -> None:
    assert patient_id is not None, "per-patient stage"
    paths = Paths.from_config(cfg)
    # 1. load Paths.windows(patient_id); drop suppressed windows if decision says so
    # 2. clouds.meets_min_coverage -> else record exclusion and return
    # 3. clouds.draw_subsamples -> main indices; also the two variants:
    #    occupancy_equalized_subsample, continuous_background_mask
    # 4. save Paths.clouds(patient_id)
    raise NotImplementedError(f"Stage 6 for {patient_id}; output -> {paths.clouds(patient_id)}")
