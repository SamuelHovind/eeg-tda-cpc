"""Controls and sensitivity analyses (each re-runs the primary test with one thing changed)."""

from __future__ import annotations

from typing import Any

from eegtda.config import Config

SENSITIVITIES: tuple[str, ...] = (
    "continuous_background_only",  # control: windows from continuous background only
    "occupancy_equalized",  # 'which states' vs 'how long'
    "raw_scale_landscapes",  # no scale normalization
    "cpc_1_2_vs_4_5",  # labelled sensitivity outcome contrast
    "exclude_non_neurological_cpc5",
    "gaussian_null",  # sensitivity only, never a validity claim
    "alternative_window_length",
    "alternative_band",
)


def run_sensitivities(cfg: Config, subset: str, which: tuple[str, ...] = SENSITIVITIES) -> dict[str, Any]:
    raise NotImplementedError("Stage 11")
