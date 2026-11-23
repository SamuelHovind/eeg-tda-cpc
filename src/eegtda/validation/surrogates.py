"""Multivariate spectrum-preserving surrogates (Prichard-Theiler style)."""

from __future__ import annotations

import numpy as np


def phase_randomize(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Phase-randomize a (n_channels, n_samples) recording.

    The SAME random phase shift per frequency is applied to every channel, so each channel's power
    spectrum AND the full cross-spectrum (hence linear coupling) are preserved exactly, while
    nonlinear structure and non-stationarity are destroyed. Independent per-channel shifts would
    wipe out coupling and are NOT what this does.
    """
    n = x.shape[-1]
    spec = np.fft.rfft(x, axis=-1)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=spec.shape[-1])
    theta[0] = 0.0  # DC stays real
    if n % 2 == 0:
        theta[-1] = 0.0  # Nyquist stays real
    return np.fft.irfft(spec * np.exp(1j * theta), n=n, axis=-1)
