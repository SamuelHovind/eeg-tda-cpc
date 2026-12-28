"""Artifact detection. The rules apply to every SUB-EPOCH (windows/subepochs.py); a
flagged sub-epoch is left out of the dwPLI estimate, never interpolated (interpolation fabricates
connectivity).

Flags (schemas.ARTIFACT_FLAGS): flatline, extreme_amplitude, high_frequency (muscle), line_noise.
Heartbeat, electrode pops and single noisy electrodes have no rule of their own. All thresholds are
absolute. The segment is the (19, n) array AFTER the re-reference.
"""

from __future__ import annotations

import numpy as np

from eegtda.config import ArtifactCfg

HF_BAND_HZ = (30.0, 45.0)  # "EMG" band; the signal is already low-passed at 45 Hz
TOTAL_BAND_HZ = (1.0, 45.0)


def high_frequency_ratio(window: np.ndarray, sfreq: float) -> float:
    """Median over channels of power in 30-45 Hz / power in 1-45 Hz (Hann periodogram)."""
    n = window.shape[1]
    x = window - window.mean(axis=1, keepdims=True)
    pw = np.abs(np.fft.rfft(x * np.hanning(n), axis=1)) ** 2
    f = np.fft.rfftfreq(n, 1 / sfreq)
    hf = pw[:, (f >= HF_BAND_HZ[0]) & (f <= HF_BAND_HZ[1])].sum(axis=1)
    tot = pw[:, (f >= TOTAL_BAND_HZ[0]) & (f <= TOTAL_BAND_HZ[1])].sum(axis=1)
    return float(np.median(hf / np.maximum(tot, 1e-30)))


def detect_artifacts(
    window: np.ndarray,
    sfreq: float,
    cfg: ArtifactCfg,
    flat_fraction: float = 0.0,
    mains_ratio: float = float("nan"),
    mains_uv: float = float("inf"),
) -> list[str]:
    """Flags raised for one (n_channels, n_samples) window, in schemas.ARTIFACT_FLAGS order.

    `flat_fraction` and `mains_ratio` are the Stage 1 QC values for the window's 5 s bins (largest
    share of flat channels; mean mains share and size). Mains noise under `mains_min_uv` is accepted: the
    notch removes it, and its share is large only because the EEG is very quiet. Stage 1 measures them on the native
    signal and before the notch, which is why they are passed in and not recomputed here.
    flatline: a channel is constant in the native signal for a whole 5 s bin (`flat_fraction` > 0)
    or has a standard deviation under `flatline_max_uv` over the window. That limit has to sit far
    below the noise of suppressed EEG (std of roughly 0.5-3 uV): a suppressed window is real data
    and must not be dropped as a dead channel.
    """
    flags: list[str] = []
    if flat_fraction > 0.0 or bool((window.std(axis=1) < cfg.flatline_max_uv).any()):
        flags.append("flatline")
    if float(np.abs(window).max()) > cfg.extreme_amplitude_uv:
        flags.append("extreme_amplitude")
    if high_frequency_ratio(window, sfreq) > cfg.high_freq_power_ratio:
        flags.append("high_frequency")
    if np.isfinite(mains_ratio) and mains_ratio >= cfg.mains_power_ratio and mains_uv >= cfg.mains_min_uv:
        flags.append("line_noise")
    return flags
