"""Delay-embedding loops of the signal itself: part 2 of Milestone 1 (2026-12-22).

Part 1 asks how electrodes are coupled (one dot = one electrode). Here one dot is a MOMENT: the
values of all 19 electrodes now and at six later delays, 133 numbers. Moments that look alike lie
close together, so a signal that keeps returning to the same states draws loops.

Construction (2026-12-23, before any result on real data was read): the standard one. The Vietoris-Rips
filtration grows the neighbourhood radius from 0 until every loop is filled (ripser), which gives the
H1 persistence diagram: one bar (birth, death) per loop, in units of the cloud's median distance, so
amplitude and spread drop out. Standard summaries of the diagram, each averaged over 5 s segments:
  longest    maximum persistence, the longest bar (Perea and Harer 2015)          reported, not judged
  total      total persistence, the sum of the bars = the area under the Betti-1 curve
  entropy    persistent entropy of the bar lengths (Atienza et al. 2020): many equal loops = high
  landscape  area of the persistence landscape = sum of (bar length)^2 / 4      reported, not judged
  level10    loops at ONE radius, the 10th percentile of the distances          reported, not judged
  betti0     mean length of the H0 bars = area under the Betti-0 curve per point: how far apart the
             points lie, not a loop measure                                     reported, not judged
  curve      the Betti-1 curve itself (loops at each radius in CURVE)           reported, not judged
`level10` was the only readout until 2026-12-23. The level was arbitrary: in simulations the count at
5 or 20 % ranked patients quite differently (rank correlation 0.2-0.3 with the count at 10 %).
A steady rhythm gives one long bar, noise many short ones: MORE loops means LESS regular.
Sensitivity to the settings (2026-12-24, simulated patients: all points or 150, 5 or 9 delays, longer or
shorter delays, 10 s segments): total and entropy rank the patients almost the same way (0.90-1.00).
`longest` does not: 0.65 between 5 s and 10 s segments at the same point density, 0.04 with 300 points
in both, and no relation to how strong the rhythm is (-0.03). So it cannot carry a verdict.

Electrodes (decided 2026-12-22, before any real data; docs/pipeline.md): `dl_` uses all 19 and is
the ONE judged readout. Neighbouring electrodes are strongly related, so the 133 coordinates hold
few real dimensions; in simulations this did as well as five principal components, without having
to choose their number or scale, and better than Fp1, C3 and O1 or one cloud per electrode. `dl3_`
uses the three electrodes of Bhaduri 2026 (arXiv 2612.11605) and is reported for comparison only.
Other settings follow that study: 5 s, seven coordinates per electrode, delay = first zero crossing
of the autocorrelation. Ours: 300 points per cloud (there 500), the delay set per half of the
recording instead of per dataset, and the full filtration instead of one level.
  segments     of the same 8 minutes as the pooled network, in Stage 2's reference; a segment is used
               only when every sub-epoch touching it passed the artifact checks
  scaling      per electrode, robust z-score over the segments of one half, so amplitude drops out.
               Very weak EEG then looks like noise: read the readout next to suppression
  halves       first and second half of the windows, each with its own scaling and delay, so that
               they share no data
  surrogates   per segment, iterated amplitude-adjusted phase randomisation with the same random
               phases in all electrodes: same spectra, cross-spectra and amplitudes, nothing else.
               Descriptive: in simulations the surrogates
               reproduce most of the readout, so it summarises the regularity of the signal and is
               NOT evidence of nonlinear dynamics. The network readouts have the same standing, so
               this is reported and not a gate.
"""

from __future__ import annotations

import numpy as np

from eegtda.schemas import CHANNELS_1020

JUDGED = ("total", "entropy")  # default; configs/m1_rules.yaml `judged_signal`
SUMMARIES = ("longest", "total", "entropy", "landscape", "level10")
CURVE = np.round(np.arange(0.10, 1.301, 0.05), 2)  # radius / median distance
IAAFT_ITERATIONS = 15


def channel_index(names: list[str]) -> list[int]:
    alias = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
    canon = list(CHANNELS_1020)
    back = {v: k for k, v in alias.items()}
    out = []
    for n in names:
        hit = next((m for m in (n, alias.get(n), back.get(n)) if m in canon), None)
        if hit is None:
            raise ValueError(f"delay.comparison_channels: unknown electrode {n!r}")
        out.append(canon.index(hit))
    return out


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


def distances(seg: np.ndarray, delay: int, dim: int, n_points: int) -> np.ndarray:
    """Distance matrix of the delay cloud of one standardised (C, T) segment."""
    m = seg.shape[1] - (dim - 1) * delay
    if m < 4:
        raise ValueError(f"segment of {seg.shape[1]} samples is too short for delay {delay}")
    x = np.concatenate([seg[:, i * delay : i * delay + m] for i in range(dim)]).T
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


def patient_readouts(conn: dict[str, np.ndarray], rng: np.random.Generator, dim: int = 7,
                     n_points: int = 300, quantile: float = 0.10, n_surrogates: int = 2,
                     min_segments: int = 12, comparison: list[str] | None = None,
                     ) -> dict[str, np.ndarray]:  # fmt: skip
    """dl_* (all electrodes) and, with `comparison`, dl3_* (those electrodes only) from Stage 3's
    dl_x (S, C, T) and dl_half (S,): for each of SUMMARIES the mean over segments, per half (`_half`)
    and of the surrogates (`_surr`, `_surr_half`), and dl_curve. NaN when either half has fewer than
    `min_segments` clean segments; {} when Stage 3 stored no segments."""
    if "dl_x" not in conn:
        return {}
    x, half = np.asarray(conn["dl_x"], dtype=float), np.asarray(conn["dl_half"])
    kw = {"dim": dim, "n_points": n_points, "quantile": quantile, "min_segments": min_segments}
    out = _readout("dl", x, half, rng, n_surrogates=n_surrogates, **kw)
    if comparison:
        x3 = x[:, channel_index(comparison)]
        out.update(_readout("dl3", x3, half, rng, n_surrogates=0, **kw))
    return out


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


def _readout(name: str, x: np.ndarray, half: np.ndarray, rng: np.random.Generator, dim: int,
             n_points: int, quantile: float, n_surrogates: int, min_segments: int) -> dict[str, np.ndarray]:  # fmt: skip
    n = np.array([(half == i).sum() for i in range(2)])
    k = len(SUMMARIES)
    blank = np.full((1, k + CURVE.size), np.nan)
    v, s, tau = [blank] * 2, [blank] * 2, np.full(2, np.nan)
    if n.min() >= min_segments:
        v, s = [], []
        for i in range(2):
            seg = standardise(x[half == i])
            t = embedding_delay(seg)
            tau[i] = t
            one = lambda w: summarise(distances(w, t, dim, n_points), quantile)  # noqa: E731, B023
            v.append(np.array([one(w) for w in seg]))
            s.append(np.array([np.mean([one(surrogate(w, rng)) for _ in range(n_surrogates)], axis=0)
                               for w in seg]) if n_surrogates else blank)  # fmt: skip
    whole, surr = np.concatenate(v).mean(axis=0), np.concatenate(s).mean(axis=0)
    h, hs = np.array([a.mean(axis=0) for a in v]), np.array([a.mean(axis=0) for a in s])
    out = {"curve": whole[k:], "delay_half": tau, "n_half": n}
    for j, c in enumerate(SUMMARIES):
        out.update({c: whole[j], f"{c}_half": h[:, j], f"{c}_surr": surr[j], f"{c}_surr_half": hs[:, j]})
    return {f"{name}_{a}": np.array(b) for a, b in out.items()}
