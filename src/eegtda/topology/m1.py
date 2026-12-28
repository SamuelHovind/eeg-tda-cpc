"""Loops of the coupling network (part 1 of the study).

Links are ranked after the level of each electrode is removed, so that one strong electrode does not
decide the order, and enter one at a time, strongest first, up to the complete graph; no threshold is
chosen. Every measure is the value of the network minus the median of the patient's own surrogates,
which go through identical steps. A single chance link can close a 4-electrode loop, so each value is
the mean over AVG_DRAWS copies of the network with its own noise level added.

  longest_avg    log(death / birth) of the longest loop       judged
  total_avg      sum of all bar lengths (Betti-1 curve area)  judged
  entropy_avg, landscape_avg, count_avg, maxlog               reported
  curve, vec     Betti-1 at every rank; landscapes and persistence image (for classify.py)
  loop_nodes     electrodes in the shortest cycle through the link that opens the longest loop; 4 is
                 also what ONE lagged source pair gives through volume conduction

Bands (patient_readouts): 4-13 Hz (`ta`, the main one), theta, alpha, delta, and `dist`: 4-13 Hz with the
mean of each quartile of electrode distance removed as well. That
also removes rings of neighbouring electrodes, so it is reported only.
A high value is a property of the electrode network, not evidence of a ring in the brain.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from eegtda.topology.graph_topology import EDGES, N_EDGES, edge_ranks, loop_bars, residual
from eegtda.topology.vectors import image, landscapes

JUDGED = ("longest_avg", "total_avg")
READOUTS = (*JUDGED, "entropy_avg", "count_avg", "landscape_avg", "maxlog")  # in the order of `summary`
AVG_DRAWS = 20
COUNT_DENSITIES = (0.05, 0.10, 0.15, 0.20, 0.25)
GRID = np.linspace(0.02, 0.8, 40)  # share of edges included
BIRTH, LENGTH = np.linspace(0.02, 0.68, 12), np.linspace(0.02, 0.42, 9)
N_VECTOR = GRID.size * 3 + BIRTH.size * LENGTH.size


def thresholds(vals: np.ndarray, alpha: float = 0.05, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(upper, lower) order-statistic thresholds of n null values: a value above `upper` (below
    `lower`) has a rank p-value (1 + #null at least as extreme) / (n + 1) <= alpha. Sample
    quantiles of a few dozen draws would give tails of about 7 % at a nominal 5 %."""
    v = np.sort(np.asarray(vals, dtype=float), axis=axis)
    n = v.shape[axis]
    k = max(1, int(np.floor(alpha * (n + 1))))
    return np.take(v, n - k, axis=axis), np.take(v, k - 1, axis=axis)


def bar_ranks(z: np.ndarray, distance: bool = False) -> np.ndarray:
    """(n, 2) ranks (1 = strongest link) at which each loop of the network opens and closes."""
    return loop_bars(edge_ranks(residual(z, distance)))


def summary(z: np.ndarray, distance: bool = False) -> np.ndarray:
    """[longest log ratio, total persistence, entropy, mean loop count at COUNT_DENSITIES, landscape
    area, then Betti-1 at every rank, three landscapes and the persistence image] of one network."""
    d, e = bar_ranks(z, distance), N_EDGES
    if not d.size:
        return np.zeros(5 + e + N_VECTOR)
    ranks = np.arange(1, e + 1)
    curve = ((d[:, :1] <= ranks) & (d[:, 1:] > ranks)).sum(axis=0)
    cuts = np.rint(np.array(COUNT_DENSITIES) * e).astype(int)
    x = (d[:, 1] - d[:, 0]) / e
    p = x / x.sum()
    return np.array([np.log(d[:, 1] / d[:, 0]).max(), x.sum(), -(p * np.log(p)).sum(), curve[cuts - 1].mean(),
                     (x**2).sum() / 4, *curve, *landscapes(d / e, GRID), *image(d / e, BIRTH, LENGTH)])  # fmt: skip


def loop_nodes(z: np.ndarray) -> float:
    """Length of the shortest cycle through the edge that opens the longest loop (NaN: no loop)."""
    d = bar_ranks(z)
    if not d.size:
        return float("nan")
    birth = int(d[np.argmax(d[:, 1] / d[:, 0]), 0])
    rank = edge_ranks(residual(z))
    a, b = EDGES[np.flatnonzero(rank == birth)[0]]
    nb: dict[int, list[int]] = {}
    for i, j in EDGES[rank < birth]:
        nb.setdefault(int(i), []).append(int(j))
        nb.setdefault(int(j), []).append(int(i))
    dist, queue = {int(a): 1}, [int(a)]
    for x in queue:  # breadth first; the list grows while it is read
        for y in nb.get(x, []):
            if y not in dist:
                dist[y] = dist[x] + 1
                queue.append(y)
    return float(dist.get(int(b), np.nan))


def score(z: np.ndarray, surrogates: np.ndarray, rng: np.random.Generator, distance: bool = False) -> dict[str, Any]:
    """Excess of each readout over the surrogate median, with rank p-values in both tails."""
    s = np.asarray(surrogates, dtype=float)
    nets = np.vstack([np.asarray(z, dtype=float)[None], s])
    sd = s.std(axis=0)
    raw = np.array([summary(v, distance)[0] for v in nets])
    avg = np.zeros((len(nets), 5 + nets.shape[1] + N_VECTOR))
    for _ in range(AVG_DRAWS):
        avg += [summary(v, distance) for v in nets + sd * rng.normal(size=nets.shape)]
    avg /= AVG_DRAWS
    cols = dict(zip(READOUTS, (*avg[:, :5].T, raw)))
    out: dict[str, Any] = {}
    out["curve"], out["vec"] = np.split(avg[0, 5:] - avg[1:, 5:].mean(axis=0), [nets.shape[1]])
    for k, v in cols.items():
        out[k] = float(v[0] - np.median(v[1:]))
        out[f"{k}_p_upper"] = float((1 + np.sum(v[1:] >= v[0])) / len(v))
        out[f"{k}_p_lower"] = float((1 + np.sum(v[1:] <= v[0])) / len(v))
    return out


def patient_readouts(conn: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """m1_{band}_{readout}[_p_upper|_p_lower|_half (2,)] from Stage 3's pn_* arrays; {} without them."""
    out: dict[str, np.ndarray] = {}
    for name in ("ta", "dist", "theta", "alpha", "delta"):
        src, distance = ("ta", True) if name == "dist" else (name, False)
        if f"pn_{src}_z" not in conn:
            continue
        sc = score(conn[f"pn_{src}_z"], conn[f"pn_{src}_surrogates"], rng, distance)
        halves = [score(conn[f"pn_{src}_halves"][i], conn[f"pn_{src}_half_surrogates"][i], rng, distance) for i in range(2)]
        if name != "ta":  # the long vectors are used for the main band only
            sc.pop("curve"), sc.pop("vec")
        out.update({f"m1_{name}_{k}": np.asarray(v) for k, v in sc.items()})
        out.update({f"m1_{name}_{k}_half": np.array([h[k] for h in halves], dtype=float) for k in READOUTS})
    if out:
        out["m1_ta_loop_nodes"] = np.asarray(loop_nodes(conn["pn_ta_z"]))
    return out
