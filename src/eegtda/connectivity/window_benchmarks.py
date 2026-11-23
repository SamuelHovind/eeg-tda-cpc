"""Classical window-level benchmarks computed alongside connectivity (schemas.WINDOW_BENCHMARK_COLUMNS)."""

from __future__ import annotations

import numpy as np


def window_benchmarks(
    window: np.ndarray, sfreq: float, bands_hz: dict[str, list[float]], mean_dwpli: float
) -> dict[str, float]:
    """amplitude (uV), suppression fraction, absolute/relative band power per band, mean dwPLI.
    These are the comparators the topological features must add to."""
    raise NotImplementedError("Stage 3")
