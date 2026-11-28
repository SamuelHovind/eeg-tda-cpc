"""Within-window surrogate null for "coupling above estimation noise" (Stage 3).

Two constructions (config `connectivity.surrogate_method`):

signflip (default). With no consistent phase lag between two channels, the sign of each
sub-epoch's imaginary cross-spectrum I_k = Im(X_i,k conj(X_j,k)) is symmetric. A surrogate
multiplies the I_k by random signs and recomputes the debiased wPLI^2: the null distribution of
the estimator given the data's own |I_k|, whatever the signals look like. One sign per channel
pair and BLOCK of consecutive sub-epochs, the same in every frequency bin: overlapping
sub-epochs share samples, so neighbouring I_k are correlated, and flipping them independently
makes the null too narrow (upper tail 7.1-7.3 % at 5 % nominal); blocks of 2 x the overlap span
(4 sub-epochs at 50 % overlap) keep that correlation. Simulated with no lagged coupling (19
channels, 60 s, 2 s / 50 % sub-epochs, one shared zero-lag source plus noise; 12 windows each,
blocks of 4): 4.8-6.2 % of data edges below the surrogates' 5th percentile and 4.9-6.2 % above
their 95th, for noise alone, a stable 7.3 Hz rhythm and periodic discharges. Pairs get independent signs, so the
surrogate edges are independent across pairs.

shift (the first construction, kept for comparison). Each channel's sequence of sub-epochs is
circularly shifted by whole sub-epochs, so channel i's sub-epoch k meets channel j's sub-epoch
k + s_j - s_i. This only removes coupling from signals that lose their phase within the shift:
a shared signal that keeps its rhythm (a stable oscillation, ECG, periodic discharges) gets a
consistent non-zero lag in the surrogate, which dwPLI then counts as coupling. In the same
simulation 47 % (stable sinusoid) and 100 % (periodic discharges) of data edges fell below the
surrogates' 5th percentile; on the npz test data 49 %. Shifts are spread evenly round the K
positions (every pair at least floor(K / C) apart; reported when below `min_gap`).

The threshold is the 95th percentile of all n_surrogates x n_edges null values pooled, which
assumes a similar noise level across edges (true for the debiased estimator) and is much less
noisy than a per-edge percentile.
"""

from __future__ import annotations

import numpy as np

from eegtda.connectivity.dwpli import dwpli_from_spectra

SURROGATE_METHODS = ("signflip", "shift")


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


def signflip_null(
    spectra: np.ndarray, n_surrogates: int, rng: np.random.Generator, block: int = 1
) -> np.ndarray:
    """(n_surrogates, n_edges) debiased wPLI^2 with the sign of each pair's imaginary
    cross-spectrum flipped at random per block of `block` consecutive sub-epochs (same sign in
    every bin; blocks start at a random offset per surrogate)."""
    k, c, _ = spectra.shape
    iu = np.triu_indices(c, k=1)
    im = np.imag(spectra[:, iu[0], :] * np.conj(spectra[:, iu[1], :]))  # (K, E, F)
    sa = np.abs(im).sum(axis=0)
    s2 = (im**2).sum(axis=0)
    den = sa**2 - s2
    block = max(int(block), 1)
    out = np.empty((n_surrogates, iu[0].size))
    for r in range(n_surrogates):
        which = (np.arange(k) + int(rng.integers(block))) // block
        signs = rng.choice((-1.0, 1.0), size=(int(which.max()) + 1, iu[0].size))
        s1 = (im * signs[which][:, :, None]).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            est = np.where(den > 0, (s1**2 - s2) / den, 0.0)
        out[r] = est.mean(axis=-1)
    return out


def surrogate_null(
    spectra: np.ndarray,
    n_surrogates: int,
    rng: np.random.Generator,
    overlap: float,
    method: str = "signflip",
) -> dict[str, float | np.ndarray]:
    """Null values (n_surrogates, n_edges), their pooled 95th percentile, and whether every
    channel pair was at least `min_gap` sub-epochs apart in every surrogate (shift only; always
    True for signflip)."""
    if method not in SURROGATE_METHODS:
        raise ValueError(f"surrogate_method {method!r} not in {SURROGATE_METHODS}")
    if method == "signflip":
        null = signflip_null(spectra, n_surrogates, rng, block=2 * min_gap_for(overlap))
        return {"null": null, "q95": float(np.quantile(null, 0.95)), "gap_ok": True}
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
