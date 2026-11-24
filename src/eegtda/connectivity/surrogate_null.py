"""Within-window surrogate null for "coupling above estimation noise" (Stage 3).

The used sub-epochs of a window are in time order, (K, C, F) spectra. One surrogate gives each
channel its own circular shift of that sequence, so channel i's sub-epoch k meets channel j's
sub-epoch k + s_j - s_i: different moments, no consistent phase lag, but each channel keeps its
own spectra and the estimate keeps the same K. wPLI^2 of the shifted spectra is a draw from this
window's no-coupling distribution.

Shifts: with sub-epoch overlap, neighbouring sub-epochs share samples, so a relative shift of
less than `min_gap` sub-epochs (2 at 50 % overlap) would keep part of the real coupling. The 19
channels get slots spread evenly round the K positions (random slot order and rotation per
surrogate), so every pair is at least floor(K / C) apart; the module reports when that is less
than `min_gap` (e.g. K = 29 with 19 channels). The threshold is the 95th percentile of all
n_surrogates x n_edges null values pooled, which assumes a similar noise level across edges
(true for the debiased estimator) and is much less noisy than a per-edge percentile.
"""

from __future__ import annotations

import numpy as np

from eegtda.connectivity.dwpli import dwpli_from_spectra


def min_gap_for(overlap: float) -> int:
    """Smallest sub-epoch distance with no shared samples: ceil(1 / (1 - overlap))."""
    return int(np.ceil(1.0 / (1.0 - overlap) - 1e-9))


def channel_shifts(n_used: int, n_channels: int, rng: np.random.Generator) -> np.ndarray:
    """Distinct circular shifts, spread evenly round n_used positions, in random channel order."""
    if n_used < n_channels:
        raise ValueError(f"{n_used} sub-epochs cannot give {n_channels} channels distinct shifts")
    slots = np.floor(np.arange(n_channels) * n_used / n_channels).astype(np.int64)
    return (slots[rng.permutation(n_channels)] + rng.integers(n_used)) % n_used


def min_pair_distance(shifts: np.ndarray, n_used: int) -> int:
    d = np.abs(shifts[:, None] - shifts[None, :]) % n_used
    d = np.minimum(d, n_used - d)
    np.fill_diagonal(d, n_used)
    return int(d.min())


def surrogate_null(
    spectra: np.ndarray, n_surrogates: int, rng: np.random.Generator, overlap: float
) -> dict[str, float | np.ndarray]:
    """Null values (n_surrogates, n_edges), their pooled 95th percentile, and whether every
    channel pair was at least `min_gap` sub-epochs apart in every surrogate."""
    k, c, _ = spectra.shape
    iu = np.triu_indices(c, k=1)
    null = np.empty((n_surrogates, iu[0].size))
    gap_ok = True
    for r in range(n_surrogates):
        s = channel_shifts(k, c, rng)
        gap_ok &= min_pair_distance(s, k) >= min_gap_for(overlap)
        idx = (np.arange(k)[:, None] + s[None, :]) % k  # (K, C): row k of channel c
        shifted = spectra[idx, np.arange(c)[None, :], :]
        null[r] = dwpli_from_spectra(shifted)[iu]
    return {"null": null, "q95": float(np.quantile(null, 0.95)), "gap_ok": bool(gap_ok)}


def fraction_above(z: np.ndarray, q95: float) -> float:
    """Share of the window's edges above the pooled null 95th percentile (about 0.05 if uncoupled)."""
    return float(np.mean(np.asarray(z) > q95))
