"""Ordinary measures of the signal, from the same clean 5 s pieces as the loops of the signal.

Each is calculated per electrode and then averaged (SIGNAL_MEASURES, for both parts of the study).
SPATIAL_MEASURES (signal part only) add how the electrodes differ and relate. Why each one is here:
docs/6_ordinary_measures_and_sources.md.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from eegtda.topology.delay import embedding_delay, standardise

SHARE_BANDS = ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0))
PAIR_BANDS = ((0.5, 4.0), (4.0, 13.0), (13.0, 45.0))
_SHARES = tuple(f"log_share_{a:g}_{b:g}" for a, b in SHARE_BANDS)
SIGNAL_MEASURES: tuple[str, ...] = (
    "log_amplitude",  # log RMS
    *_SHARES[:4],  # log share of the power in 0.5-45 Hz
    "spectral_slope",  # log-log slope, 1-40 Hz
    "spectral_entropy",
    "permutation_entropy",  # order 4, lag 3 samples, 0-1
    "log_kurtosis",
    "abs_skewness",
    "amplitude_cv",  # variation of the RMS over 0.5 s
    "band_variability",  # SD over time of log band power (1 s), mean over four bands
    "band_autocorrelation",  # its correlation from one second to the next, within the 5 s pieces
    "sharpness",  # log kurtosis of the 16 ms steps of the 1-30 Hz signal: sharp waves of any shape
)  # fmt: skip
_SPREAD = (*_SHARES, "spectral_entropy", "permutation_entropy", "log_kurtosis", "amplitude_cv")
N_EIGEN = 5
SPATIAL_MEASURES: tuple[str, ...] = (
    _SHARES[4],
    *(f"spread_{k}" for k in _SPREAD),  # SD between electrodes
    *(f"log_eigenvalue_{i + 1}" for i in range(N_EIGEN)),  # shares of variance: how many patterns
    "mean_abs_correlation",
    *(f"mean_coherence_{a:g}_{b:g}" for a, b in PAIR_BANDS),
    "embedding_delay",
)


def _perm_entropy(x: np.ndarray, order: int = 4, lag: int = 3) -> float:
    """Of (S, T) pieces of one electrode."""
    v = np.lib.stride_tricks.sliding_window_view(x, (order - 1) * lag + 1, axis=-1)[..., ::2, ::lag]
    code = (np.argsort(v, axis=-1) * order ** np.arange(order)).sum(axis=-1)
    p = np.unique(code, return_counts=True)[1] / code.size
    return float(-(p * np.log(p)).sum() / np.log(24))


def _log_kurtosis(x: np.ndarray) -> np.ndarray:
    """Per electrode of (C, S, T)."""
    return np.log(np.maximum((x**4).mean(axis=(1, 2)) / np.maximum((x**2).mean(axis=(1, 2)), 1e-30) ** 2, 1e-12))


def _spectra(x: np.ndarray, sfreq: float, seconds: float, step: float) -> tuple[np.ndarray, np.ndarray]:
    """(frequencies, (C, S, pieces, F) Hann spectra) of (C, S, T)."""
    n = int(round(seconds * sfreq))
    w = np.lib.stride_tricks.sliding_window_view(x, n, axis=2)[:, :, :: int(round(step * sfreq))]
    return np.fft.rfftfreq(n, 1 / sfreq), np.fft.rfft((w - w.mean(axis=3, keepdims=True)) * np.hanning(n), axis=3)


def signal_measures(seg: np.ndarray, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    """(SIGNAL_MEASURES, SPATIAL_MEASURES) of (S, C, T) clean pieces in uV; NaN with fewer than two."""
    if len(seg) < 2:
        return np.full(len(SIGNAL_MEASURES), np.nan), np.full(len(SPATIAL_MEASURES), np.nan)
    x = np.moveaxis(np.asarray(seg, dtype=float), 1, 0)  # (C, S, T)
    x = x - x.mean(axis=2, keepdims=True)
    c = len(x)
    sd = np.maximum(np.sqrt((x**2).mean(axis=(1, 2))), 1e-12)
    f, s = _spectra(x, sfreq, 2.0, 1.0)
    p = np.maximum((np.abs(s) ** 2).mean(axis=(1, 2)), 1e-30)
    use = (f >= 0.5) & (f < 45)
    q = p[:, use] / p[:, use].sum(axis=1, keepdims=True)
    fit = (f >= 1) & (f <= 40)
    n05 = int(round(0.5 * sfreq))
    rms = np.sqrt((x[..., : x.shape[2] // n05 * n05].reshape(c, len(seg), -1, n05) ** 2).mean(axis=3))
    f1, s1 = _spectra(x, sfreq, 1.0, 1.0)
    bp = np.stack([np.log(np.maximum((np.abs(s1[..., (f1 >= a) & (f1 < b)]) ** 2).sum(axis=3), 1e-30))
                   for a, b in SHARE_BANDS[:4]])  # (4, C, S, seconds)  # fmt: skip
    dev = bp - bp.mean(axis=3, keepdims=True)
    ac = (dev[..., 1:] * dev[..., :-1]).mean(axis=(2, 3)) / np.maximum((dev**2).mean(axis=(2, 3)), 1e-30)
    y = sosfiltfilt(butter(4, (1.0, 30.0), "bandpass", fs=sfreq, output="sos"), x, axis=2)
    lag = max(1, int(round(0.016 * sfreq)))
    each = {  # per electrode
        "log_amplitude": np.log(sd),
        **{k: np.log(np.maximum(q[:, (f[use] >= a) & (f[use] < b)].sum(axis=1), 1e-9))
           for k, (a, b) in zip(_SHARES, SHARE_BANDS)},
        "spectral_slope": np.polyfit(np.log(f[fit]), np.log(p[:, fit]).T, 1)[0],
        "spectral_entropy": -(q * np.log(q)).sum(axis=1),
        "permutation_entropy": np.array([_perm_entropy(e) for e in x]),
        "log_kurtosis": _log_kurtosis(x),
        "abs_skewness": np.abs((x**3).mean(axis=(1, 2)) / sd**3),
        "amplitude_cv": rms.std(axis=(1, 2)) / np.maximum(rms.mean(axis=(1, 2)), 1e-12),
        "band_variability": bp.std(axis=(2, 3)).mean(axis=0),
        "band_autocorrelation": ac.mean(axis=0),
        "sharpness": _log_kurtosis(y[..., lag:] - y[..., :-lag]),
    }  # fmt: skip
    r = np.corrcoef(standardise(np.asarray(seg, dtype=float)).swapaxes(0, 1).reshape(c, -1))
    eig = np.sort(np.linalg.eigvalsh(r))[::-1][:N_EIGEN] / c
    iu, coh = np.triu_indices(c, 1), []
    flat = s.reshape(c, -1, f.size)
    for a, b in PAIR_BANDS:
        m = (f >= a) & (f < b)
        cross = np.einsum("ikf,jkf->ijf", flat[..., m], np.conj(flat[..., m])) / flat.shape[1]
        coh.append(float((np.abs(cross) ** 2 / (p[:, None, m] * p[None, :, m]))[iu].mean()))
    return (np.array([each[k].mean() for k in SIGNAL_MEASURES]),
            np.array([each[_SHARES[4]].mean(), *(each[k].std() for k in _SPREAD), *np.log(np.maximum(eig, 1e-9)),
                      float(np.abs(r[iu]).mean()), *coh,
                      float(embedding_delay(standardise(np.asarray(seg, dtype=float))))]))  # fmt: skip
