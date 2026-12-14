"""Classical window-level benchmarks computed alongside connectivity (Stage 3).

All from the sub-epochs that entered the band's dwPLI^2 estimate, so the benchmark and the
connectivity describe the same data. Absolute microvolt units (the harmonized signal is in uV).

  amplitude_uv              median over channels of the SD over the used sub-epochs (primary band)
  band_power_abs_{band}     mean over channels of the power in the band (uV^2), Hann periodogram
                            averaged over that band's used sub-epochs
  band_power_rel_{band}     the same divided by the power in 1-45 Hz
  mean_dwpli_{band}         mean dwPLI^2 over the 171 edges
  spectral_entropy          normalized Shannon entropy of the 1-45 Hz power spectrum, mean over
                            channels (primary band's sub-epochs): 1 = flat (white) spectrum,
                            near 0 = power in one frequency
  power_rel_beta            13-30 Hz power relative to 1-45 Hz (primary band's sub-epochs): a crude
                            sedation proxy for a Stage 9 sensitivity analysis, not a comparator

These are the comparators the topological features must add to (Stage 6 aggregates them).
"""

from __future__ import annotations

import numpy as np

from eegtda.connectivity.dwpli import SubEpochDesign, segment_starts

TOTAL_BAND_HZ = (1.0, 45.0)


def _segments(
    window: np.ndarray, sfreq: float, design: SubEpochDesign, indices: np.ndarray
) -> np.ndarray:
    n_seg = int(round(design.sub_epoch_s * sfreq))
    starts = segment_starts(window.shape[1], n_seg, design.overlap)
    return np.stack([window[:, s : s + n_seg] for s in starts[np.asarray(indices, dtype=np.int64)]])


def amplitude_uv(
    window: np.ndarray, sfreq: float, design: SubEpochDesign, indices: np.ndarray
) -> float:
    segs = _segments(window, sfreq, design, indices)  # (K, C, n)
    return float(np.median(segs.std(axis=-1).mean(axis=0)))


def _periodogram(
    window: np.ndarray, sfreq: float, design: SubEpochDesign, indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(frequencies, (C, F) power per bin in uV^2) - Hann, one-sided, averaged over sub-epochs."""
    segs = _segments(window, sfreq, design, indices)
    n = segs.shape[-1]
    w = np.hanning(n)
    x = (segs - segs.mean(axis=-1, keepdims=True)) * w
    p = np.abs(np.fft.rfft(x, axis=-1)) ** 2 / (n * np.sum(w**2))
    p[..., 1 : (n + 1) // 2] *= 2.0  # one-sided: double all bins except DC (and Nyquist if n even)
    return np.fft.rfftfreq(n, 1.0 / sfreq), p.mean(axis=0)


def spectral_entropy(
    window: np.ndarray, sfreq: float, design: SubEpochDesign, indices: np.ndarray
) -> float:
    """Mean over channels of -sum p_f log p_f / log(n_bins), p = power share per bin in 1-45 Hz."""
    f, spec = _periodogram(window, sfreq, design, indices)
    sel = (f >= TOTAL_BAND_HZ[0]) & (f < TOTAL_BAND_HZ[1])
    p = spec[:, sel]
    tot = p.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(tot > 0, p / tot, np.nan)
        h = -np.nansum(np.where(q > 0, q * np.log(q), 0.0), axis=-1) / np.log(sel.sum())
    h = np.where(tot[:, 0] > 0, h, np.nan)
    return float(np.nanmean(h)) if np.isfinite(h).any() else float("nan")


def band_power(
    window: np.ndarray,
    sfreq: float,
    design: SubEpochDesign,
    indices: np.ndarray,
    band_hz: tuple[float, float],
) -> tuple[float, float]:
    """(absolute power in the band, relative to 1-45 Hz), mean over channels, in uV^2.

    Hann periodogram per sub-epoch, scaled so that summing the one-sided spectrum gives the
    variance of the tapered segment (Parseval with the taper's power), averaged over sub-epochs.
    """
    f, spec = _periodogram(window, sfreq, design, indices)  # (C, F)
    in_band = (f >= band_hz[0]) & (f < band_hz[1])
    total = (f >= TOTAL_BAND_HZ[0]) & (f < TOTAL_BAND_HZ[1])
    absolute = spec[:, in_band].sum(axis=-1)
    tot = spec[:, total].sum(axis=-1)
    rel = np.where(tot > 0, absolute / np.maximum(tot, 1e-30), np.nan)
    return float(absolute.mean()), float(np.nanmean(rel)) if np.isfinite(rel).any() else float(
        "nan"
    )


# Sedation proxy (Stage 9 sensitivity only): propofol and benzodiazepines raise beta power, so
# relative 13-30 Hz power is a crude stand-in for the unrecorded sedation. Power only, no coupling.
BETA_HZ = (13.0, 30.0)


def window_benchmarks(
    window: np.ndarray,
    sfreq: float,
    bands: dict[str, tuple[float, float]],
    designs: dict[str, SubEpochDesign],
    used: dict[str, np.ndarray],
    mean_dwpli: dict[str, float],
    primary: str,
) -> dict[str, float]:
    """Benchmark columns for one window; NaN for a band without used sub-epochs."""
    out: dict[str, float] = {}
    if used.get(primary) is not None and len(used[primary]):
        out["amplitude_uv"] = amplitude_uv(window, sfreq, designs[primary], used[primary])
        out["spectral_entropy"] = spectral_entropy(window, sfreq, designs[primary], used[primary])
        out["power_rel_beta"] = band_power(window, sfreq, designs[primary], used[primary], BETA_HZ)[1]
    else:
        out["amplitude_uv"] = out["spectral_entropy"] = out["power_rel_beta"] = float("nan")
    for band, lim in bands.items():
        idx = used.get(band)
        if idx is None or not len(idx):
            out[f"band_power_abs_{band}"] = out[f"band_power_rel_{band}"] = float("nan")
        else:
            out[f"band_power_abs_{band}"], out[f"band_power_rel_{band}"] = band_power(
                window, sfreq, designs[band], idx, (float(lim[0]), float(lim[1]))
            )
        out[f"mean_dwpli_{band}"] = float(mean_dwpli.get(band, float("nan")))
    return out
