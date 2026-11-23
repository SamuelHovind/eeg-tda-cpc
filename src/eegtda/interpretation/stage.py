"""Stage 12 entry point (global, exploratory, outcome-linked except the Mapper atlas).

There is NO human EEG review in this project: the only expert information available is whatever is
already annotated in the data. Interpretation is therefore quantitative: which filtration scales
differ (stats.curves), which patients drive the primary statistic and which windows drive a
patient's long H0 bars, described by the window-level benchmarks and any existing annotations.
"""

from __future__ import annotations

from eegtda.config import Config
from eegtda.paths import Paths


def run(cfg: Config, patient_id: str | None = None) -> None:
    paths = Paths.from_config(cfg)
    # 1. driver_description.describe_scale_regions: where on the scale the groups differ (from Stage 11)
    # 2. driver_description.patient_influence: leave-one-out influence on the primary statistic
    # 3. windows_of_interest: extreme states, long MST edges, cycle supports of the longest H1 bars,
    #    each paired with matched comparison windows (same recording-time bin and background class)
    # 4. driver_description.describe_windows: standardized benchmark differences + background mix
    # 5. mapper_atlas.build_atlas for each variant (outcome-blind), node enrichment by CPC afterwards
    # 6. figures: exemplar state clouds / trajectories coloured by time, a few per group
    raise NotImplementedError(f"Stage 12; output -> {paths.interpretation_dir}")
