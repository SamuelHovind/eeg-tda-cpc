"""Artifact detection. Pipeline v2 applies the rules to every SUB-EPOCH (windows/subepochs.py); a
flagged sub-epoch is left out of the dwPLI estimate, never interpolated (interpolation fabricates
connectivity). Drop rates are tracked by group and must be reported.

Implemented flags (schemas.ARTIFACT_FLAGS): flatline, extreme_amplitude, high_frequency,
line_noise. NOT implemented yet: electrode_pop, ecg, bad_channel; extreme amplitude and the
flat-channel rule catch most of what they would.

All thresholds are absolute (uV or fractions), proposed, and to be calibrated outcome-blind in the
pilot. The segment is the (19, n) array AFTER the chosen re-reference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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
) -> list[str]:
    """Flags raised for one (n_channels, n_samples) window, in schemas.ARTIFACT_FLAGS order.

    `flat_fraction` and `mains_ratio` are the Stage 1 QC values for the window's 5 s bins (largest
    share of flat channels; mean mains-line power share). Stage 1 measures them on the native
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
    if np.isfinite(mains_ratio) and mains_ratio >= cfg.mains_power_ratio:
        flags.append("line_noise")
    return flags


def drop_rates(window_tables: pd.DataFrame, group_by: list[str]) -> pd.DataFrame:
    """Per group: windows, share invalid, and share raising each flag (counts and shares only).
    Group by site where a site column exists; by CPC for reporting only, never as an input."""
    flags = window_tables["artifact_flags"].fillna("").astype(str)
    names = sorted({f for cell in flags for f in cell.split(";") if f})
    frame = window_tables[group_by].copy() if group_by else pd.DataFrame(index=window_tables.index)
    if not group_by:
        frame["_all"] = "all"
        group_by = ["_all"]
    frame["n_windows"] = 1
    frame["n_invalid"] = (~window_tables["is_valid"].astype(bool)).astype(int)
    for name in names:
        frame[f"n_{name}"] = flags.map(lambda cell, name=name: name in cell.split(";")).astype(int)
    out = frame.groupby(group_by, as_index=False, dropna=False).sum(numeric_only=True)
    out["frac_invalid"] = out["n_invalid"] / out["n_windows"]
    for name in names:
        out[f"frac_{name}"] = out[f"n_{name}"] / out["n_windows"]
    return out
