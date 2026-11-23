"""Stage 10 entry point (global, outcome-blind)."""

from __future__ import annotations

from eegtda.config import Config
from eegtda.paths import Paths


def run(cfg: Config, patient_id: str | None = None) -> None:
    paths = Paths.from_config(cfg)
    # 1. surrogates: phase_randomize real segments (pilot patients), push through Stages 3-9;
    #    the pipeline must separate real from surrogate.
    # 2. simulation: simulate_state_switching with planted differences -> full pipeline;
    #    planted differences must be recovered, null simulations must give no group effect.
    # 3. gaussian_null (sensitivity only): cloud-level excess curves for a few patients.
    # 4. write reports to paths.validation_dir
    raise NotImplementedError(f"Stage 10; output -> {paths.validation_dir}")
