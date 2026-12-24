"""Milestone 1 Betti-1 readouts (version 2, 2026-12-22) on the pooled patient network.

Ranking: dwPLI^2 residuals after electrode levels and electrode-distance quartiles, rank filtration
of the clique complex (topology/graph_topology.py). Every readout is the excess over the median of
the patient's balanced surrogates, which go through identical steps.

Candidates, all from the whole filtration (edges added one at a time, strongest first, to the
complete graph; no density is chosen) and averaged over noise. The same three as in the signal part
(2026-12-24; count_avg was judged before, total and entropy were not):
  longest_avg  log(death / birth) of the longest H1 bar
  total_avg    total H1 persistence = area under the Betti-1 curve over all densities
  entropy_avg  persistent entropy of the bar lengths
Reported only
  landscape_avg  area of the persistence landscape = sum of (bar length)^2 / 4, averaged over noise
  count_avg    loops open at 5, 10, 15, 20 and 25 % edge density (mean), averaged over noise
  curve        Betti-1 at every rank, averaged over noise, minus the surrogates' mean
  vec          three landscapes and the persistence image, likewise (for classify.py)
  maxlog       the longest bar without noise averaging (the version 1 readout)
  loop_nodes   electrodes in the shortest cycle through the edge that opens the longest loop;
               4 is also what ONE lagged source pair produces through volume conduction

Averaging over noise: AVG_DRAWS copies of the network, each edge shifted by its own surrogate SD,
scored and averaged. One chance cross-connection closes a 4-electrode loop, so a single reading is
unstable. In 600 simulated patients the split-half reliability rose from 0.74 to 0.87 (longest)
and from 0.79 to 0.89 (count); the numbers say which readout to prefer, not what to expect on
real EEG. A high value is a property of the sensor network, not evidence of a cortical ring.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from eegtda.topology.graph_topology import edge_filtration, flag_complex, flag_persistence, residual
from eegtda.topology.vectors import image, landscapes

CANDIDATES = ("longest_avg", "total_avg", "entropy_avg")
READOUTS = (*CANDIDATES, "count_avg", "landscape_avg", "maxlog")
AVG_DRAWS = 20
VERSION = 5  # of the calculation; stage 4 keeps an earlier result only with the same version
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


def bar_ranks(z: np.ndarray) -> np.ndarray:
    """(n, 2) integer edge ranks (1 = strongest) at which each H1 bar of z's residual opens and closes."""
    f = edge_filtration(residual(z, True), "norm")
    d = np.asarray(flag_persistence(f)[1], dtype=float).reshape(-1, 2)
    return np.rint(d * f.size).astype(int)


def summary(z: np.ndarray) -> np.ndarray:
    """[longest log ratio, total persistence, entropy, mean loop count at COUNT_DENSITIES, landscape
    area, then Betti-1 at every rank, three landscapes and the persistence image] of one network."""
    d, e = bar_ranks(z), np.asarray(z).size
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
    e = np.asarray(z).size
    rank = np.rint(edge_filtration(residual(z, True), "norm") * e).astype(int)
    edges = flag_complex(int(round((1 + np.sqrt(1 + 8 * e)) / 2))).edges
    a, b = edges[np.flatnonzero(rank == birth)[0]]
    nb: dict[int, list[int]] = {}
    for i, j in edges[rank < birth]:
        nb.setdefault(int(i), []).append(int(j))
        nb.setdefault(int(j), []).append(int(i))
    dist, queue = {int(a): 1}, [int(a)]
    for x in queue:  # breadth first; the list grows while it is read
        for y in nb.get(x, []):
            if y not in dist:
                dist[y] = dist[x] + 1
                queue.append(y)
    return float(dist.get(int(b), np.nan))


def score(z: np.ndarray, surrogates: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    """Excess of each readout over the surrogate median, with rank p-values in both tails."""
    s = np.asarray(surrogates, dtype=float)
    nets = np.vstack([np.asarray(z, dtype=float)[None], s])
    sd = s.std(axis=0)
    raw = np.array([summary(v)[0] for v in nets])
    avg = np.zeros((len(nets), 5 + nets.shape[1] + N_VECTOR))
    for _ in range(AVG_DRAWS):
        avg += [summary(v) for v in nets + sd * rng.normal(size=nets.shape)]
    avg /= AVG_DRAWS
    cols = dict(zip(READOUTS, (*avg[:, :5].T, raw)))
    out: dict[str, Any] = {}
    out["curve"], out["vec"] = np.split(avg[0, 5:] - avg[1:, 5:].mean(axis=0), [nets.shape[1]])
    for k, v in cols.items():
        out[k] = float(v[0] - np.median(v[1:]))
        out[f"{k}_p_upper"] = float((1 + np.sum(v[1:] >= v[0])) / len(v))
        out[f"{k}_p_lower"] = float((1 + np.sum(v[1:] <= v[0])) / len(v))
    return out


def plant_ring(z: np.ndarray, nodes: list[int], strength: float) -> np.ndarray:
    """z with `strength` added to the edges of the chordless cycle through `nodes` (in order).
    A code check only: detecting it in noise says nothing about cortical rings."""
    n = int(round((1 + np.sqrt(1 + 8 * z.size)) / 2))
    iu = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(*np.triu_indices(n, k=1)))}
    out = np.array(z, dtype=float)
    for a, b in zip(nodes, nodes[1:] + nodes[:1]):
        out[iu[(min(a, b), max(a, b))]] += strength
    return out


def patient_readouts(conn: dict[str, np.ndarray], rng: np.random.Generator,
                     bands: tuple[str, ...] = ("ta", "theta", "alpha")) -> dict[str, np.ndarray]:  # fmt: skip
    """m1_{band}_{readout}[_p_upper|_p_lower] and, for the pooled band, m1_ta_{readout}_half (2,)
    and m1_ta_loop_nodes, from Stage 3's pn_* arrays (empty if there is no pooled network)."""
    out: dict[str, np.ndarray] = {}
    for band in bands:
        if f"pn_{band}_z" not in conn:
            continue
        sc = score(conn[f"pn_{band}_z"], conn[f"pn_{band}_surrogates"], rng)
        out.update({f"m1_{band}_{k}": np.asarray(v) for k, v in sc.items()})
        if band != "ta":
            continue
        out["m1_ta_loop_nodes"] = np.asarray(loop_nodes(conn["pn_ta_z"]))
        halves = [score(conn["pn_ta_halves"][i], conn["pn_ta_half_surrogates"][i], rng) for i in range(2)]
        for k in READOUTS:
            out[f"m1_ta_{k}_half"] = np.array([h[k] for h in halves], dtype=float)
    return out
