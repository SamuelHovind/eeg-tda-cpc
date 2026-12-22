"""Classical single-channel EEG measures of the pooled windows (Milestone 1 comparators, 2026-12-22).

A topological readout counts as non-redundant only against the measures it is compared with, so this
list is deliberately broad and fixed before the real pilot: amplitude, spectrum, complexity, how
amplitude and spectrum change over time, and waveform sharpness (periodic discharges).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

SIGNAL_MEASURES: tuple[str, ...] = (
    "log_amplitude",  # log RMS
    "rel_delta", "rel_theta", "rel_alpha", "rel_beta",  # share of 1-40 Hz power (1-4, 4-8, 8-13, 13-30 Hz)
    "spectral_slope",  # log-log slope, 1-40 Hz
    "spectral_entropy",
    "permutation_entropy",  # order 4, lag 3 samples, 0-1
    "log_kurtosis",
    "abs_skewness",
    "amplitude_cv",  # coefficient of variation of the RMS over 0.5 s
    "band_variability",  # SD over time of log band power (2 s), mean over the four bands
    "band_autocorrelation",  # its lag-1 (2 s) correlation inside windows
    "sharpness",  # |skewness| of the 16 ms increments of the 1-30 Hz signal: sharp asymmetric discharges
)  # fmt: skip
BANDS = ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0))


def _perm_entropy(x: np.ndarray, order: int = 4, lag: int = 3) -> float:
    v = np.lib.stride_tricks.sliding_window_view(x, (order - 1) * lag + 1, axis=-1)[..., ::2, ::lag]
    code = (np.argsort(v, axis=-1) * order ** np.arange(order)).sum(axis=-1)
    out = []
    for c in np.moveaxis(code, 1, 0).reshape(code.shape[1], -1):  # per channel over all windows
        p = np.unique(c, return_counts=True)[1] / c.size
        out.append(-(p * np.log(p)).sum())
    return float(np.mean(out) / np.log(24))


def signal_measures(windows: list[np.ndarray], sfreq: float) -> np.ndarray:
    """SIGNAL_MEASURES of (C, T) windows of equal length (referenced, in uV), averaged over channels."""
    x = np.stack([np.asarray(w, dtype=float) for w in windows])  # (W, C, T)
    w, c, t = x.shape
    x = x - x.mean(axis=2, keepdims=True)
    n4 = int(round(4 * sfreq))
    f, p = welch(x, sfreq, nperseg=min(n4, t), axis=2)
    p = p.mean(axis=(0, 1))
    m = (f >= 1) & (f <= 40)
    f, p = f[m], np.maximum(p[m], 1e-30)
    q = p / p.sum()
    rel = [float(q[(f >= a) & (f < b)].sum()) for a, b in BANDS]
    n05 = int(round(0.5 * sfreq))
    rms = np.sqrt((x[..., : t // n05 * n05].reshape(w, c, -1, n05) ** 2).mean(axis=3)).mean(axis=1)  # (W, n)
    n2 = int(round(2 * sfreq))
    s = np.abs(np.fft.rfft(x[..., : t // n2 * n2].reshape(w, c, -1, n2) * np.hanning(n2), axis=3)) ** 2
    ff = np.fft.rfftfreq(n2, 1 / sfreq)
    bp = np.stack([np.log(np.maximum(s[..., (ff >= a) & (ff < b)].sum(axis=3).mean(axis=1), 1e-30)) for a, b in BANDS])
    dev = bp - bp.mean(axis=(1, 2), keepdims=True)  # (4, W, n)
    var = (dev**2).mean(axis=(1, 2))
    ac = (dev[..., 1:] * dev[..., :-1]).mean(axis=(1, 2)) / np.maximum(var, 1e-30)
    sd = np.maximum(x.std(axis=(0, 2), keepdims=True), 1e-12)
    z = x / sd
    y = sosfiltfilt(butter(4, (1.0, 30.0), "bandpass", fs=sfreq, output="sos"), x, axis=2)
    lag = max(1, int(round(0.016 * sfreq)))
    d = y[..., lag:] - y[..., :-lag]
    sharp = np.abs((d**3).mean(axis=(0, 2)) / np.maximum(d.std(axis=(0, 2)), 1e-12) ** 3)
    return np.array([
        np.log(max(float(np.sqrt((x**2).mean())), 1e-12)), *rel,
        np.polyfit(np.log(f), np.log(p), 1)[0], -(q * np.log(q)).sum(), _perm_entropy(x),
        np.log(max(float((z**4).mean()), 1e-12)), np.abs((z**3).mean(axis=(0, 2))).mean(),
        rms.std() / max(float(rms.mean()), 1e-12), np.sqrt(var).mean(), ac.mean(), sharp.mean(),
    ])  # fmt: skip
