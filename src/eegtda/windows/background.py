"""Suppression in ABSOLUTE microvolts, never relative to the patient: relative limits would flag
different events in a suppressed patient than in a continuous one.

A moment is suppressed when the peak-to-peak amplitude within a sliding `local_window_s` is below
`suppression_threshold_uv` in at least `channel_percentile` % of the channels, for at least
`suppression_min_duration_s`. The whole of a flat window counts, not only its centre: otherwise every
flat stretch loses one window and those shorter than two windows are missed. Very weak, slow EEG can
also stay below the limit for that long and then counts as suppressed (docs, 4). The channels are the 18
differences between neighbouring electrodes (harmonize.bipolar), as in the ACNS standard (Hirsch 2021):
in the average reference one loose electrode puts its noise on all channels, and in the recording's own
reference a disturbed reference does.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, maximum_filter1d, minimum_filter1d

from eegtda.config import BackgroundCfg


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[(start, stop)) of maximal True stretches."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def suppression_fraction(window: np.ndarray, sfreq: float, cfg: BackgroundCfg) -> float:
    """Share of a (channels, samples) window in suppression."""
    n = max(int(round(cfg.local_window_s * sfreq)), 2)
    ptp = maximum_filter1d(window, n, axis=1, mode="nearest") - minimum_filter1d(window, n, axis=1, mode="nearest")
    low = np.percentile(ptp, cfg.channel_percentile, axis=0) < cfg.suppression_threshold_uv
    low = binary_dilation(low, np.ones(n, dtype=bool))  # from the centres of the flat windows to all they cover
    need = int(round(cfg.suppression_min_duration_s * sfreq))
    return sum(b - a for a, b in _runs(low) if b - a >= need) / window.shape[1]
