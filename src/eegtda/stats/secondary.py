"""Secondary (temporal) endpoint vs outcome."""

from __future__ import annotations

import pandas as pd


def temporal_endpoint_test(
    temporal: pd.DataFrame, outcome: pd.Series, benchmarks: pd.DataFrame, covariates: pd.DataFrame
) -> dict[str, float]:
    """Locked recurrence scalar vs outcome, adjusted for autocorrelation (the comparator) and
    benchmarks. Leave-and-return variant reported as secondary."""
    raise NotImplementedError("Stage 11")
