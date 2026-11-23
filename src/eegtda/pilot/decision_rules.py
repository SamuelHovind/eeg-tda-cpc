"""Pre-specified rules that turn pilot reliability results into proposed decisions.

The thresholds (e.g. cfg.pilot.reliability_ratio_floor) must be registered BEFORE the pilot is
inspected. The rules only *propose*; locking is an explicit, logged act: `eegtda decisions lock`.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from eegtda.config import Config


def propose_decisions(cfg: Config, reliability: pd.DataFrame) -> dict[str, Any]:
    """Return proposals for: window_length_s, band, suppressed_windows_in_primary_cloud, reference.

    Suppressed windows: if their dwPLI is indistinguishable from estimation noise, propose
    excluding them from the primary cloud and treat suppression time as a benchmark instead.
    """
    raise NotImplementedError("Stage 4")
