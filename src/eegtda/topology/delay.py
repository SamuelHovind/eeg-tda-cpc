"""Delay-embedding loops of the signal itself: part 2 of Milestone 1 (2026-12-22).

Part 1 asks how electrodes are coupled (one dot = one electrode). Here one dot is a MOMENT: the
values of all 19 electrodes now and at six later delays, 133 numbers. Moments that look alike lie
close together, so a signal that keeps returning to the same states draws loops. The readout is the
number of loops (Betti-1 of the Vietoris-Rips complex) at the 10th percentile of the distances,
averaged over 5 s segments. A steady rhythm gives 1, two rhythms 2, noise many: MORE loops means
LESS regular, not more rhythm.

Electrodes (decided 2026-12-22, before any real data; docs/pipeline.md): `dl_` uses all 19 and is
the ONE judged readout. Neighbouring electrodes are strongly related, so the 133 coordinates hold
few real dimensions; in simulations this did as well as five principal components, without having
to choose their number or scale, and better than Fp1, C3 and O1 or one cloud per electrode. `dl3_`
uses the three electrodes of Bhaduri 2026 (arXiv 2612.11605) and is reported for comparison only.
Other settings follow that study: 5 s, seven coordinates per electrode, delay = first zero crossing
of the autocorrelation. Ours: 300 points per cloud (there 500), the delay set per half of the
recording instead of per dataset, and the mean loop count as the only readout.
  segments     of the same 8 minutes as the pooled network, in Stage 2's reference; a segment is used
               only when every sub-epoch touching it passed the artifact checks
  scaling      per electrode, robust z-score over the segments of one half, so amplitude drops out.
               Very weak EEG then looks like noise: read the readout next to suppression
  halves       first and second half of the windows, each with its own scaling and delay, so that
               they share no data
  surrogates   per segment, iterated amplitude-adjusted phase randomisation with the same random
               phases in all electrodes: same spectra, cross-spectra and amplitudes, nothing else.
               `excess` = loops minus surrogate loops. Descriptive: in simulations the surrogates
               reproduce most of the readout, so it summarises the regularity of the signal and is
               NOT evidence of nonlinear dynamics. The network readouts have the same standing, so
               this is reported and not a gate.
"""

from __future__ import annotations

import numpy as np

from eegtda.schemas import CHANNELS_1020
from eegtda.topology.rips_betti import betti1

READOUT = "loops"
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


def loops(seg: np.ndarray, delay: int, dim: int, n_points: int, quantile: float) -> int:
    """Betti-1 of the delay cloud of one standardised (C, T) segment."""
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
    up = np.triu_indices(len(d2), 1)
    d = np.sqrt(d2)
    d = np.maximum(d, d.T)
    return betti1(d <= np.quantile(d[up], quantile))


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
    dl_x (S, C, T) and dl_half (S,). NaN when either half has fewer than `min_segments` clean
    segments; {} when Stage 3 stored no segments."""
    if "dl_x" not in conn:
        return {}
    x, half = np.asarray(conn["dl_x"], dtype=float), np.asarray(conn["dl_half"])
    kw = {"dim": dim, "n_points": n_points, "quantile": quantile, "min_segments": min_segments}
    out = _readout("dl", x, half, rng, n_surrogates=n_surrogates, **kw)
    if comparison:
        x3 = x[:, channel_index(comparison)]
        out.update(_readout("dl3", x3, half, rng, n_surrogates=min(n_surrogates, 1), **kw))
    return out


def _readout(name: str, x: np.ndarray, half: np.ndarray, rng: np.random.Generator, dim: int,
             n_points: int, quantile: float, n_surrogates: int, min_segments: int) -> dict[str, np.ndarray]:  # fmt: skip
    n = np.array([(half == i).sum() for i in range(2)])
    if n.min() < min_segments:
        v, s, tau = [np.array([np.nan])] * 2, [np.array([np.nan])] * 2, np.full(2, np.nan)
    else:
        v, s, tau = [], [], np.empty(2)
        for i in range(2):
            seg = standardise(x[half == i])
            t = embedding_delay(seg)
            tau[i] = t
            v.append(np.array([loops(w, t, dim, n_points, quantile) for w in seg], dtype=float))
            s.append(np.array([np.mean([loops(surrogate(w, rng), t, dim, n_points, quantile)
                                        for _ in range(n_surrogates)]) if n_surrogates else np.nan
                               for w in seg]))  # fmt: skip
    h, hs = np.array([a.mean() for a in v]), np.array([a.mean() for a in s])
    whole, surr = np.concatenate(v).mean(), np.concatenate(s).mean()
    out = {"loops": whole, "loops_half": h, "surrogate": surr, "surrogate_half": hs,
           "excess": whole - surr, "excess_half": h - hs, "delay_half": tau, "n_half": n}  # fmt: skip
    return {f"{name}_{k}": np.array(a) for k, a in out.items()}
