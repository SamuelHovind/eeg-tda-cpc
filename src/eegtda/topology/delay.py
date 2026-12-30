"""Shared steps of the delay embedding, and the loops of all 19 electrodes in ONE cloud (`dl_`).

The judged signal measures use one electrode at a time (one_electrode.py). The
version here was judged before and is reported only (`all19_` in the reports): one dot is a moment of
all 19 electrodes, their values now and at six later delays, 133 numbers.

Construction: the Vietoris-Rips filtration grows the neighbourhood radius from 0 until every loop is
filled (ripser), which gives one bar (birth, death) per loop, in units of the cloud's median
distance. Mean over the 5 s segments of
  longest    maximum persistence, the longest bar (Perea and Harer 2015)
  total      total persistence, the sum of the bars = the area under the Betti-1 curve
  entropy    persistent entropy of the bar lengths (Atienza et al. 2020)
  landscape  area of the persistence landscape = sum of (bar length)^2 / 4
  level10    loops at ONE radius, the 10th percentile of the distances (an arbitrary level; for
             comparison only)
  betti0     mean length of the H0 bars: how far apart the points lie, not a loop measure
  curve      the Betti-1 curve (loops at each radius in CURVE)
A steady rhythm gives one long bar, noise many short ones: MORE loops means LESS regular.
Sensitivity to the settings (simulated patients: all points or 150, 5 or 9 delays, longer or
shorter delays, 10 s segments): total and entropy rank the patients almost the same way (0.90-1.00);
`longest` does not (0.65 between 5 s and 10 s segments at the same point density).

  segments     5 s, of the same minutes as the pooled network, in Stage 2's reference; used only when
               every sub-epoch touching it passed the artifact checks
  scaling      per electrode, robust z-score over the segments of one half, so amplitude drops out.
               Very weak EEG then looks like noise: read the measures next to suppression
  halves       first and second half of the windows, each with its own scaling and delay, so that
               they share no data
  delay        first zero crossing of the autocorrelation (as Bhaduri 2026, arXiv 2612.11605)
  surrogates   iterated amplitude-adjusted phase randomisation (one_electrode.py gives it one electrode
               with matched ends; from several electrodes at once each spectrum fits less well)
"""

from __future__ import annotations

import numpy as np

SUMMARIES = ("longest", "total", "entropy", "landscape", "level10")
CURVE = np.round(np.arange(0.10, 1.301, 0.05), 2)  # radius / median distance
IAAFT_ITERATIONS = 15


def clean_segments(x: np.ndarray, clean: np.ndarray, starts: np.ndarray, sub_len: int,
                   length: int) -> np.ndarray:  # fmt: skip
    """(S, C, length) consecutive segments of a (C, T) window whose sub-epochs are all clean."""
    clean, starts = np.asarray(clean, dtype=bool), np.asarray(starts)
    out = []
    for a in range(0, x.shape[1] - length + 1, length):
        touch = (starts < a + length) & (starts + sub_len > a)
        if touch.any() and clean[touch].all():
            out.append(x[:, a : a + length])
    return np.stack(out) if out else np.empty((0, x.shape[0], length))


def standardise(seg: np.ndarray) -> np.ndarray:
    """Robust z-score per electrode over all segments (S, C, T)."""
    med = np.median(seg, axis=(0, 2), keepdims=True)
    mad = np.median(np.abs(seg - med), axis=(0, 2), keepdims=True)
    return (seg - med) / (1.4826 * mad + 1e-9)


def embedding_delay(seg: np.ndarray, shortest: int = 3, longest: int = 31) -> int:
    """First zero crossing (samples) of the autocorrelation, averaged over segments and electrodes."""
    x = seg - seg.mean(axis=2, keepdims=True)
    n = x.shape[2]
    ac = np.fft.irfft((np.abs(np.fft.rfft(x, 2 * n, axis=2)) ** 2).mean(axis=(0, 1)))[: longest + 1]
    below = np.flatnonzero(ac <= 0)
    return int(np.clip(below[0] if below.size else longest, shortest, longest))


def distances(seg: np.ndarray, delay: int, dim: int, n_points: int, centred: bool = False) -> np.ndarray:
    """Distance matrix of the delay cloud of one standardised (C, T) segment. centred: every dot minus its
    own mean and scaled to length 1 (Perea and Harer 2015), so that only the shape of the window counts."""
    m = seg.shape[1] - (dim - 1) * delay
    if m < 4:
        raise ValueError(f"segment of {seg.shape[1]} samples is too short for delay {delay}")
    x = np.concatenate([seg[:, i * delay : i * delay + m] for i in range(dim)]).T
    if centred:
        x = x - x.mean(axis=1, keepdims=True)
        x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
    s = (x**2).sum(axis=1)
    d2 = np.maximum(s[:, None] + s - 2 * x @ x.T, 0)
    if m > n_points:  # farthest-point sampling: spread the points over the cloud
        pick, near = [0], d2[0].copy()
        for _ in range(n_points - 1):
            j = int(near.argmax())
            pick.append(j)
            np.minimum(near, d2[j], out=near)
        d2 = d2[np.ix_(pick, pick)]
    d = np.sqrt(d2)
    d = np.maximum(d, d.T)
    np.fill_diagonal(d, 0)
    return d


def bars(d: np.ndarray) -> np.ndarray:
    """(n, 2) births and deaths of the loops over the whole Rips filtration of a distance matrix."""
    from ripser import ripser

    # beyond this radius one point is a neighbour of all others, so no loop can be left
    end = 1.0001 * float(d.max(axis=1).min())
    b = np.asarray(ripser(d, maxdim=1, distance_matrix=True, thresh=end)["dgms"][1], dtype=float).reshape(-1, 2)
    return b[np.isfinite(b).all(axis=1) & (b[:, 1] > b[:, 0])]


def summarise(d: np.ndarray, quantile: float) -> np.ndarray:
    """SUMMARIES, then the Betti-1 curve, of one cloud."""
    v = d[np.triu_indices(len(d), 1)]
    med, cut = float(np.median(v)), float(np.quantile(v, quantile))
    b = bars(d)
    if not len(b) or med <= 0:
        return np.zeros(len(SUMMARIES) + CURVE.size)
    n = float(((b[:, 0] <= cut) & (b[:, 1] > cut)).sum())
    b = b / med
    x = b[:, 1] - b[:, 0]
    p = x / x.sum()
    curve = ((b[:, :1] <= CURVE) & (b[:, 1:] > CURVE)).sum(axis=0)
    return np.array([x.max(), x.sum(), -(p * np.log(p)).sum(), (x**2).sum() / 4, n, *curve])


def surrogate(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Multivariate IAAFT of (C, T): keeps each electrode's values and spectrum and the phase
    differences between electrodes (Schreiber and Schmitz 2000)."""
    f = np.fft.rfft(x, axis=1)
    amp, ph = np.abs(f), np.angle(f)
    srt = np.sort(x, axis=1)
    y = x[:, rng.permutation(x.shape[1])]
    for _ in range(IAAFT_ITERATIONS):
        dev = np.angle(np.fft.rfft(y, axis=1)) - ph
        shift = np.arctan2(np.sin(dev).sum(axis=0), np.cos(dev).sum(axis=0))
        y = np.fft.irfft(amp * np.exp(1j * (ph + shift)), x.shape[1], axis=1)
        y = np.take_along_axis(srt, np.argsort(np.argsort(y, axis=1), axis=1), axis=1)
    return y


def patient_readouts(conn: dict[str, np.ndarray], dim: int = 7, n_points: int = 300, quantile: float = 0.10,
                     min_segments: int = 12) -> dict[str, np.ndarray]:  # fmt: skip
    """dl_* from Stage 3's dl_x (S, C, T) and dl_half (S,): for each of SUMMARIES the mean over segments
    and per half (`_half`), and dl_curve. NaN when either half has fewer than `min_segments` clean
    segments; {} when Stage 3 stored no segments."""
    if "dl_x" not in conn:
        return {}
    x, half = np.asarray(conn["dl_x"], dtype=float), np.asarray(conn["dl_half"])
    n, k = np.array([(half == i).sum() for i in range(2)]), len(SUMMARIES)
    v, tau = [np.full((1, k + CURVE.size), np.nan)] * 2, np.full(2, np.nan)
    if n.min() >= min_segments:
        v = []
        for i in range(2):
            seg = standardise(x[half == i])
            tau[i] = t = embedding_delay(seg)
            v.append(np.array([summarise(distances(w, t, dim, n_points), quantile) for w in seg]))
    whole, h = np.concatenate(v).mean(axis=0), np.array([a.mean(axis=0) for a in v])
    out = {"curve": whole[k:], "delay_half": tau, "n_half": n}
    for j, c in enumerate(SUMMARIES):
        out.update({c: whole[j], f"{c}_half": h[:, j]})
    return {f"dl_{a}": np.array(b) for a, b in out.items()}


def betti0(conn: dict[str, np.ndarray], dim: int = 7, n_points: int = 300,
           min_segments: int = 12) -> dict[str, np.ndarray]:  # fmt: skip
    """dl_betti0: mean H0 bar length of the same clouds (all electrodes), in median distances."""
    from scipy.sparse.csgraph import minimum_spanning_tree

    if "dl_x" not in conn:
        return {}
    x, half, v = np.asarray(conn["dl_x"], dtype=float), np.asarray(conn["dl_half"]), []
    if min((half == i).sum() for i in range(2)) < min_segments:
        return {"dl_betti0": np.array(np.nan)}
    for i in range(2):
        seg = standardise(x[half == i])
        t = embedding_delay(seg)
        for w in seg:
            d = distances(w, t, dim, n_points)
            med = float(np.median(d[np.triu_indices(len(d), 1)]))
            # the deaths of the components are the edges of the minimum spanning tree
            v.append(minimum_spanning_tree(d).sum() / (len(d) - 1) / med if med > 0 else np.nan)
    return {"dl_betti0": np.array(np.nanmean(v))}
