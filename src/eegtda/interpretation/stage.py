"""Stage 12 entry point (global, exploratory, outcome-linked except the Mapper atlas)."""

from __future__ import annotations

from eegtda.config import Config
from eegtda.paths import Paths


def run(cfg: Config, patient_id: str | None = None) -> None:
    paths = Paths.from_config(cfg)
    # 1. windows_of_interest: extreme states, long MST edges, representative H1 cycles
    #    (for patients/groups driving the confirmed differences) + matched comparison excerpts
    # 2. mapper_atlas.build_atlas for each variant (outcome-blind), node enrichment by CPC afterwards
    # 3. review_export.export_review_packet (blinded)
    # 4. figures: exemplar state clouds / trajectories coloured by time, a few per group
    raise NotImplementedError(f"Stage 12; output -> {paths.interpretation_dir}")
