"""Is the declared sampling rate the rate the signal was really sampled at?

Everything frequency-based downstream (the 4-13 Hz band, the 0.5-45 Hz filter, the resampling
ratio) trusts the header. If a file declared 500 Hz but was acquired at 256 Hz, every frequency in
it is scaled by 500/256 and nothing else in the pipeline would notice.

Evidence used here, from the signal itself: mains interference sits at a known true frequency
(50 or 60 Hz). If the true rate is R and the declared rate is D, it appears at f_line * D / R in
the declared time base. `rate_hypotheses` scores every (R, f_line) pair by the spectral peak at
that apparent frequency. A peak at the declared position supports D; a peak elsewhere names the
rate that would put it at 50 or 60 Hz. Notch-filtered recordings show no peak and are reported as
`none`, i.e. this check is silent about them rather than wrong.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import welch

CANDIDATE_RATES_HZ = (250.0, 256.0, 500.0, 512.0, 1000.0, 1024.0, 2000.0, 2048.0)
LINE_FREQS_HZ = (50.0, 60.0)
MIN_APPARENT_HZ = 20.0  # below this a "line" could be an EEG rhythm
DETECTION_DB = 10.0


@dataclass(frozen=True)
class Hypothesis:
    true_rate_hz: float
    line_hz: float
    apparent_hz: float
    prominence_db: float


def _prominence_db(f: np.ndarray, p: np.ndarray, centre: float, half_width: float = 0.25) -> float:
    peak = (f >= centre - half_width) & (f <= centre + half_width)
    side = ((f >= centre - 4.0) & (f <= centre - 1.5)) | ((f >= centre + 1.5) & (f <= centre + 4.0))
    if not peak.any() or side.sum() < 4:
        return float("nan")
    return float(10 * np.log10(p[peak].max() / max(np.median(p[side]), 1e-30)))


def rate_hypotheses(
    x: np.ndarray,
    declared_hz: float,
    candidates: tuple[float, ...] = CANDIDATE_RATES_HZ,
    line_freqs: tuple[float, ...] = LINE_FREQS_HZ,
) -> list[Hypothesis]:
    """All (true rate, mains frequency) pairs whose apparent line position lies inside the
    declared band, sorted by spectral prominence (strongest first). The declared rate itself is
    always among the candidates."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    # fine frequency resolution (about 0.06 Hz): 500 and 512 Hz differ by 0.6 Hz at an apparent 25 Hz
    nperseg = int(min(declared_hz * 16, x.size // 4)) if x.size else 0
    if nperseg < 64:
        return []
    f, p = welch(x - x.mean(), fs=declared_hz, nperseg=nperseg, noverlap=nperseg // 2)
    rates = sorted({*candidates, float(declared_hz)})
    out = []
    for r in rates:
        for line in line_freqs:
            apparent = line * declared_hz / r
            if apparent < MIN_APPARENT_HZ or apparent > declared_hz / 2 - 6.0:
                continue
            out.append(Hypothesis(r, line, apparent, _prominence_db(f, p, apparent)))
    out = [h for h in out if np.isfinite(h.prominence_db)]
    return sorted(out, key=lambda h: -h.prominence_db)


def verdict(hyps: list[Hypothesis], declared_hz: float, min_db: float = DETECTION_DB) -> str:
    """One of:
    `declared`     a line sits where the declared rate puts 50/60 Hz (tested first: a peak at
                   exactly 50 or 60 Hz in the declared time base is hard to get any other way)
    `other:R`      no such line, but one where true rate R would put it
    `harmonic?:R`  as `other:R`, but declared/R is a whole number >= 2, so the peak is also exactly
                   where the 2nd or 4th mains harmonic of the DECLARED rate would be; this cannot
                   be told apart from a surviving harmonic when the fundamental is notch-filtered
    `ambiguous`    several unrelated rates fit equally well
    `none`         no line at all (notch filtered): the check is silent about the file
    """
    strong = [h for h in hyps if h.prominence_db >= min_db]
    if not strong:
        return "none"
    if any(h.true_rate_hz == declared_hz for h in strong):
        return "declared"
    best = strong[0]
    rates = {h.true_rate_hz for h in strong if h.prominence_db >= best.prominence_db - 6.0}
    if len(rates) > 1:
        return "ambiguous"
    ratio = declared_hz / best.true_rate_hz
    if ratio >= 2 and abs(ratio - round(ratio)) < 1e-9:
        return f"harmonic?:{best.true_rate_hz:g}"
    return f"other:{best.true_rate_hz:g}"
