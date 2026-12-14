"""Debiased weighted PLI (dwPLI), computed from tapered sub-epochs inside each window.

Why dwPLI: wPLI discards zero-lag coupling (volume conduction); the debiased form removes the
small-sample positive bias that plain wPLI^2 has (~0.12 at K=15 for uncoupled channels).
Edges are NOT divided by within-patient SD: that would reweight the metric differently per
patient and make distances incomparable across clouds.

The returned value is the debiased wPLI **squared** estimate. It can be slightly negative (do not
clip or take a square root). The debiasing removes only the diagonal (j = k) terms, so it is
unbiased under the null only if the sub-epochs' imaginary cross-spectra are independent. With 50 %
overlap they are not quite: simulated without coupling (19 channels, 60 s, 4-13 Hz, K = 59), the
mean was +0.0016 (white noise) to +0.0024 (1/f + 1 Hz-wide alpha), about 0.15 of the edge noise SD
(0.0134), and +0.006 / +0.012 for very narrow alpha (0.2 / 0.1 Hz bandwidth), part of which
remains without overlap (+0.0024 / +0.0066 at K = 30). Overlap still halves the noise SD (0.0134
vs 0.024 at K = 30). See the project note on the independent critique (2026-12-04).

Sub-epoch design (decision `sub_epoch_design`, see docs/dwpli_subepochs.md): a window of W s is
cut into K sub-epochs of L s with a given overlap and a Hann taper. Overlapping Hann sub-epochs
are nearly independent, so 50% overlap roughly doubles K (and halves the noise variance) for the
same window. Two caveats established in simulation:
  * Under TRUE coupling the debiased estimator has a finite-K downward bias (about 0.8/K at
    wPLI^2 ~ 0.55). Overlap does not remove it (K counts as ~its nominal value). Keep K fixed
    across windows and patients: drop whole windows, never single sub-epochs.
  * Compare designs only within a design; levels differ between designs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from eegtda.config import Config

Half = Literal["all", "odd", "even", "first", "second"]


@dataclass(frozen=True)
class SubEpochDesign:
    sub_epoch_s: float
    overlap: float = 0.0  # fraction in [0, 1)

    def __post_init__(self) -> None:
        if self.sub_epoch_s <= 0:
            raise ValueError("sub_epoch_s must be positive")
        if not 0.0 <= self.overlap < 1.0:
            raise ValueError("overlap must be in [0, 1)")

    @classmethod
    def from_decision(cls, value: Mapping[str, Any]) -> SubEpochDesign:
        return cls(float(value["sub_epoch_s"]), float(value.get("overlap", 0.0)))

    def n_segments(self, window_s: float) -> int:
        """K for a window of window_s seconds."""
        hop = self.sub_epoch_s * (1.0 - self.overlap)
        return int(np.floor((window_s - self.sub_epoch_s) / hop + 1e-9)) + 1


def design_for(cfg: Config, band: str | None = None) -> SubEpochDesign:
    """Sub-epoch design for a band from decision `sub_epoch_design`.

    The value is either one design for every band, {sub_epoch_s, overlap}, or one per band,
    {theta_alpha: {sub_epoch_s, overlap}, delta: {...}} (pipeline v2: longer sub-epochs for delta,
    since 2 s gives only about 1 Hz resolution). `band` defaults to the primary band.
    """
    value = cfg.decisions.get("sub_epoch_design")
    if "sub_epoch_s" in value:
        return SubEpochDesign.from_decision(value)
    name = band if band is not None else str(cfg.decisions.get("band"))
    if name not in value:
        raise KeyError(f"sub_epoch_design has no entry for band {name!r}")
    return SubEpochDesign.from_decision(value[name])


def band_for(
    cfg: Config, which: Literal["primary", "secondary"] = "primary"
) -> tuple[float, float]:
    """Resolve the primary/secondary band from decision `band` and cfg.connectivity.bands_hz."""
    primary = cfg.decisions.get("band")
    names = list(cfg.connectivity.bands_hz)
    name = primary if which == "primary" else next(n for n in names if n != primary)
    lo, hi = cfg.connectivity.bands_hz[name]
    return lo, hi


def segment_starts(n_samples: int, n_seg: int, overlap: float) -> np.ndarray:
    hop = max(1, int(round(n_seg * (1.0 - overlap))))
    return np.arange(0, n_samples - n_seg + 1, hop)


def select_segments(starts: np.ndarray, n_seg: int, n_samples: int, half: Half) -> np.ndarray:
    """Indices of the sub-epochs used for `half`.

    'first'/'second' are contiguous blocks that share no samples (sub-epochs straddling the
    midpoint are dropped), so they stay independent under overlap. 'odd'/'even' interleave; with
    overlap > 0 the two halves share data: their noise correlates (|r| < 0.02 for broadband
    signals, but 0.13 / 0.36 for alpha of 0.2 / 0.1 Hz bandwidth in simulation). Stage 3 uses
    `split_halves` (first/second of the used sub-epochs).
    """
    idx = np.arange(len(starts))
    if half == "all":
        return idx
    if half == "odd":
        return idx[::2]
    if half == "even":
        return idx[1::2]
    mid = n_samples / 2
    if half == "first":
        return idx[starts + n_seg <= mid]
    if half == "second":
        return idx[starts >= mid]
    raise ValueError(f"Unknown half {half!r}")


def split_halves(positions: np.ndarray, min_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices into `positions` (sorted sub-epoch grid positions of the used sub-epochs) of two
    equal-sized halves in time: the first m and the last m, with m reduced until the last of the
    first half and the first of the second are at least `min_gap` grid positions apart (so they
    share no samples). Unlike odd/even interleaving, the halves' noise is independent under
    overlap. Note that (h1 - h2)^2 / 4 is still not the full estimate's noise variance: for weak
    edges it is about 1.6-1.9 x too large (the null SD scales as 1/K), and for topology readouts
    about 0.45-0.6 x too small (simulation, 2026-12-04)."""
    pos = np.asarray(positions, dtype=np.int64)
    m = pos.size // 2
    while m > 0 and pos[pos.size - m] - pos[m - 1] < min_gap:
        m -= 1
    if m == 0:
        raise ValueError("too few used sub-epochs for two non-overlapping halves")
    return np.arange(m), np.arange(pos.size - m, pos.size)


def _taper(name: str, n: int) -> np.ndarray:
    if name == "hann":
        return np.hanning(n)
    if name == "boxcar":
        return np.ones(n)
    raise ValueError(f"Unknown taper {name!r} (use 'hann' or 'boxcar')")


def subepoch_spectra(
    window: np.ndarray,
    sfreq: float,
    band_hz: tuple[float, float],
    design: SubEpochDesign,
    indices: np.ndarray | None = None,
    taper: str = "hann",
) -> np.ndarray:
    """(K, C, F) tapered, mean-removed FFT of the sub-epochs `indices` (positions in the
    `segment_starts` grid of the window; all of them if None), restricted to the band's bins."""
    n_ch, n_samples = window.shape
    n_seg = int(round(design.sub_epoch_s * sfreq))
    starts = segment_starts(n_samples, n_seg, design.overlap)
    idx = np.arange(len(starts)) if indices is None else np.asarray(indices, dtype=np.int64)
    if idx.size and (idx.min() < 0 or idx.max() >= len(starts)):
        raise IndexError(f"sub-epoch index out of range (window has {len(starts)})")
    segs = (
        np.stack([window[:, s : s + n_seg] for s in starts[idx]])
        if idx.size
        else np.zeros((0, n_ch, n_seg))
    )
    segs = (segs - segs.mean(axis=-1, keepdims=True)) * _taper(taper, n_seg)
    freqs = np.fft.rfftfreq(n_seg, 1.0 / sfreq)
    in_band = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    if not in_band.any():
        raise ValueError(
            f"No frequency bins inside {band_hz} Hz for sub-epochs of {design.sub_epoch_s} s"
        )
    return np.fft.rfft(segs, axis=-1)[:, :, in_band]


def dwpli_from_spectra(x: np.ndarray, debias: bool = True) -> np.ndarray:
    """(C, C) band-averaged (debiased) wPLI^2 from (K, C, F) sub-epoch spectra; diagonal 0.

    Per bin, with I_k = Im(X_i,k conj(X_j,k)):
        dwPLI^2 = ((sum_k I_k)^2 - sum_k I_k^2) / ((sum_k |I_k|)^2 - sum_k I_k^2)
    = sum_{j!=k} I_j I_k / sum_{j!=k} |I_j||I_k| (Vinck et al. 2011); bins are then averaged.
    """
    if x.shape[0] < 2:
        raise ValueError(f"Need at least 2 sub-epochs, got {x.shape[0]}")
    im = np.imag(x[:, :, None, :] * np.conj(x[:, None, :, :]))  # (K, C, C, F)
    s1 = im.sum(axis=0)
    sa = np.abs(im).sum(axis=0)
    s2 = (im**2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        if debias:
            est = np.where(sa**2 - s2 > 0, (s1**2 - s2) / (sa**2 - s2), 0.0)
        else:
            est = np.where(sa > 0, (s1 / sa) ** 2, 0.0)
    out: np.ndarray = est.mean(axis=-1)
    np.fill_diagonal(out, 0.0)
    return out


def dwpli_matrix(
    window: np.ndarray,
    sfreq: float,
    band_hz: tuple[float, float],
    design: SubEpochDesign,
    half: Half = "all",
    taper: str = "hann",
    debias: bool = True,
) -> np.ndarray:
    """(C, C) band-averaged debiased wPLI^2 for one (C, n_samples) window; diagonal is 0.

    Uses every sub-epoch of the design (or one half of them, see `select_segments`). The tapering
    scale cancels in the ratio. `debias=False` returns plain wPLI^2 (diagnostics only: it is
    positively biased). Stage 3 uses `subepoch_spectra` + `dwpli_from_spectra` with explicit
    clean sub-epoch indices instead.
    """
    n_seg = int(round(design.sub_epoch_s * sfreq))
    starts = segment_starts(window.shape[1], n_seg, design.overlap)
    keep = select_segments(starts, n_seg, window.shape[1], half)
    if len(keep) < 2:
        raise ValueError(
            f"Need at least 2 sub-epochs, got {len(keep)} (window too short for the design)"
        )
    return dwpli_from_spectra(subepoch_spectra(window, sfreq, band_hz, design, keep, taper), debias)
