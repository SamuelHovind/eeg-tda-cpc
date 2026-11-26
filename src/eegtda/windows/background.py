"""Background class per window using ABSOLUTE microvolt rules (ACNS-style), never patient-relative:
patient-relative thresholds would flag different events in a suppressed patient than in a
continuous one.

The rules are automated and unreviewed, so the class is a descriptive benchmark, not a label. They
depend on the montage (amplitudes differ between referential and bipolar views); the window passed
in is the one after the project's re-reference. All cut-offs are in BackgroundCfg.

Definitions
  suppression:   a stretch where, in EVERY channel, the peak-to-peak amplitude within a sliding
                 `local_window_s` is below `suppression_threshold_uv`, lasting at least
                 `suppression_min_duration_s`.
  burst:         a non-suppressed stretch of at least `burst_min_duration_s` next to a suppression.
  class:         suppressed          suppression share >= suppressed_fraction_min
                 burst_suppression   share >= burst_suppression_fraction_min and >= burst_min_count bursts
                 discontinuous       share >= discontinuous_fraction_min
                 continuous          otherwise
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from eegtda.config import BackgroundCfg
from eegtda.utils.compat import zip_strict


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[(start, stop)) of maximal True stretches."""
    if mask.size == 0:
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip_strict(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def suppression_segments(window: np.ndarray, sfreq: float, cfg: BackgroundCfg) -> list[tuple[int, int]]:
    """Suppressed stretches as sample ranges."""
    span = max(int(round(cfg.local_window_s * sfreq)), 2)
    ptp = maximum_filter1d(window, span, axis=1, mode="nearest") - minimum_filter1d(window, span, axis=1, mode="nearest")
    low = ptp.max(axis=0) < cfg.suppression_threshold_uv
    need = int(round(cfg.suppression_min_duration_s * sfreq))
    return [(a, b) for a, b in _runs(low) if b - a >= need]


def suppression_fraction(window: np.ndarray, sfreq: float, cfg: BackgroundCfg) -> float:
    """Fraction of the window in suppression (segments below cfg.suppression_threshold_uv lasting
    at least cfg.suppression_min_duration_s)."""
    return sum(b - a for a, b in suppression_segments(window, sfreq, cfg)) / window.shape[1]


def count_bursts(segments: list[tuple[int, int]], n_samples: int, sfreq: float, cfg: BackgroundCfg) -> int:
    """Non-suppressed stretches of at least burst_min_duration_s adjacent to a suppression."""
    if not segments:
        return 0
    active = np.ones(n_samples, dtype=bool)
    for a, b in segments:
        active[a:b] = False
    need = int(round(cfg.burst_min_duration_s * sfreq))
    ends = {b for _, b in segments}
    starts = {a for a, _ in segments}
    return sum(1 for a, b in _runs(active) if b - a >= need and (a in ends or b in starts))


def background_features(window: np.ndarray, sfreq: float, cfg: BackgroundCfg) -> dict[str, float | int | str]:
    segs = suppression_segments(window, sfreq, cfg)
    frac = sum(b - a for a, b in segs) / window.shape[1]
    bursts = count_bursts(segs, window.shape[1], sfreq, cfg)
    if frac >= cfg.suppressed_fraction_min:
        cls = "suppressed"
    elif frac >= cfg.burst_suppression_fraction_min and bursts >= cfg.burst_min_count:
        cls = "burst_suppression"
    elif frac >= cfg.discontinuous_fraction_min:
        cls = "discontinuous"
    else:
        cls = "continuous"
    return {"suppression_fraction": float(frac), "n_bursts": int(bursts), "background_class": cls}


def classify_background(window: np.ndarray, sfreq: float, cfg: BackgroundCfg) -> str:
    """One of schemas.BACKGROUND_CLASSES: continuous | discontinuous | burst_suppression | suppressed."""
    return str(background_features(window, sfreq, cfg)["background_class"])
