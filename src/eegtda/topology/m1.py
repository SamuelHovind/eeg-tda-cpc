"""Loops of the coupling network (part 1 of the study).

Links are ranked after the level of each electrode is removed, so that one strong electrode does not
decide the order, and enter one at a time, strongest first, up to the complete graph; no threshold is
chosen. Every measure is the value of the network minus the median of the patient's own surrogates,
which go through identical steps. A single chance link can close a 4-electrode loop, so each value is
the mean over AVG_DRAWS copies of the network with its own noise level added.

The five MAIN measures of the part, tested together against CPC:
  number_avg     how many: mean number of open loops at COUNT_DENSITIES
  longest_avg    log(death / birth) of the longest loop
  total_avg      sum of all bar lengths (area under the Betti-1 curve)
  spread_avg     standard deviation of the bar lengths: high when a few are long and the rest short
  place_avg      mean birth: the share of all links that is in place when the loops open (high = late)
Compared with them:
  entropy_avg    persistent entropy of the bar lengths
  landscape_avg  area under all persistence landscapes
For figures: curve (Betti-1 at every rank), image (loops per cell of birth x length) and landscape_layers (the
first LAYERS layers), as the network minus the mean of its surrogates.
  maxlog         the longest loop without the noisy copies
  loop_nodes     electrodes in the shortest cycle through the link that opens the longest loop; 4 is
                 also what ONE lagged source pair gives through volume conduction
  longest5_avg   as longest_avg, but only loops of at least LONG_LOOP electrodes count (0 if there are
                 none), so that the 4-electrode loop of one source pair does not; it cannot see a real
                 ring of 4. Main band only, reported only
  loop4_surr     share of the patient's surrogates whose longest loop has 4 electrodes

Bands (patient_readouts): 4-13 Hz (`ta`, the main one), theta, alpha, delta, and `dist`: 4-13 Hz with the
mean of each quartile of electrode distance removed as well. That
also removes rings of neighbouring electrodes, so it is reported only.
A high value is a property of the electrode network, not evidence of a ring in the brain.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from eegtda.topology.graph_topology import EDGES, N_EDGES, N, edge_ranks, loop_bars, residual

STANDARD = ("number_avg", "longest_avg", "total_avg", "spread_avg", "place_avg", "entropy_avg", "landscape_avg")
N_MAIN = 5  # the first five are the main measures
READOUTS = (*STANDARD, "maxlog")  # in the order of `summary`
AVG_DRAWS = 20
COUNT_DENSITIES = (0.05, 0.10, 0.15, 0.20, 0.25)
LONG_LOOP = 5  # electrodes
IMAGE_BINS, LAYERS = 19, 5  # cells per side of the image (nine ranks each); layers of the landscape
LANDSCAPE_RANKS = np.arange(2, N_EDGES + 1, 3)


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
    """STANDARD, then Betti-1 at every rank, the image and the landscape (flattened), of one network."""
    d, e = bar_ranks(z, distance), N_EDGES
    if not d.size:
        return np.zeros(len(STANDARD) + e + IMAGE_BINS**2 + LAYERS * LANDSCAPE_RANKS.size)
    ranks = np.arange(1, e + 1)
    curve = ((d[:, :1] <= ranks) & (d[:, 1:] > ranks)).sum(axis=0)
    cuts = np.rint(np.array(COUNT_DENSITIES) * e).astype(int)
    x = (d[:, 1] - d[:, 0]) / e
    p = x / x.sum()
    size = e / IMAGE_BINS
    image = np.zeros((IMAGE_BINS, IMAGE_BINS))
    np.add.at(image, (((d[:, 0] - 1) // size).astype(int), ((d[:, 1] - d[:, 0] - 1) // size).astype(int)), 1)
    return np.r_[curve[cuts - 1].mean(), np.log(d[:, 1] / d[:, 0]).max(), x.sum(), x.std(), d[:, 0].mean() / e,
                 -(p * np.log(p)).sum(), (x**2).sum() / 4, curve, image.ravel(), layers(d, LANDSCAPE_RANKS, LAYERS).ravel() / e]  # fmt: skip


def layers(bars: np.ndarray, grid: np.ndarray, n: int) -> np.ndarray:
    """(n, grid) the first n layers of the persistence landscape."""
    tents = np.clip(np.minimum(grid - bars[:, :1], bars[:, 1:] - grid), 0, None)
    out = np.zeros((n, grid.size))
    top = -np.sort(-tents, axis=0)[:n]
    out[: len(top)] = top
    return out


def cycle_lengths(ranks: np.ndarray) -> np.ndarray:
    """(M, 171) ranks of M networks -> (M, 171): electrodes in the shortest cycle that the link of rank
    1, 2, ... closes among the stronger links (infinite: it joins two separate pieces)."""
    ranks = np.atleast_2d(ranks)
    row = np.arange(len(ranks))
    d = np.where(np.eye(N, dtype=bool), 0.0, np.inf)[None].repeat(len(ranks), axis=0)  # links on the shortest path
    out = np.empty(ranks.shape)
    for r, link in enumerate(np.argsort(ranks, axis=1).T):
        a, b = EDGES[link].T
        out[:, r] = d[row, a, b] + 1
        da, db = d[row, a], d[row, b]
        through = np.minimum(da[:, :, None] + db[:, None, :], db[:, :, None] + da[:, None, :]) + 1
        np.minimum(d, through, out=d)
    return out


def longest_loops(nets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each network (M, 171): log(death / birth) of the longest loop of at least LONG_LOOP electrodes
    (0: none), and the number of electrodes in the longest loop of any size (NaN: no loop)."""
    ranks = np.array([edge_ranks(residual(z)) for z in nets])
    long, size = np.zeros(len(nets)), np.full(len(nets), np.nan)
    for i, (r, length) in enumerate(zip(ranks, cycle_lengths(ranks))):
        d = loop_bars(r)
        if d.size:
            x, n = np.log(d[:, 1] / d[:, 0]), length[d[:, 0] - 1]
            long[i], size[i] = np.max(x * (n >= LONG_LOOP)), n[x.argmax()]
    return long, size


def score(z: np.ndarray, surrogates: np.ndarray, rng: np.random.Generator, distance: bool = False,
          long_loops: bool = False) -> dict[str, Any]:  # fmt: skip
    """Excess of each readout over the surrogate median, with rank p-values in both tails."""
    s = np.asarray(surrogates, dtype=float)
    nets = np.vstack([np.asarray(z, dtype=float)[None], s])
    sd = s.std(axis=0)
    raw = np.array([summary(v, distance)[STANDARD.index("longest_avg")] for v in nets])
    avg = np.zeros((len(nets), len(summary(nets[0]))))
    long = np.zeros(len(nets))
    for _ in range(AVG_DRAWS):
        copies = nets + sd * rng.normal(size=nets.shape)
        avg += [summary(v, distance) for v in copies]
        if long_loops:
            long += longest_loops(copies)[0] / AVG_DRAWS
    avg /= AVG_DRAWS
    cols = dict(zip(READOUTS, (*avg[:, : len(STANDARD)].T, raw)))
    out: dict[str, Any] = {}
    rest = avg[0, len(STANDARD) :] - avg[1:, len(STANDARD) :].mean(axis=0)
    out["curve"], image, land = np.split(rest, [N_EDGES, N_EDGES + IMAGE_BINS**2])
    out["image"], out["landscape_layers"] = image.reshape(IMAGE_BINS, IMAGE_BINS), land.reshape(LAYERS, -1)
    if long_loops:
        cols["longest5_avg"] = long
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
        sc = score(conn[f"pn_{src}_z"], conn[f"pn_{src}_surrogates"], rng, distance, name == "ta")
        halves = [score(conn[f"pn_{src}_halves"][i], conn[f"pn_{src}_half_surrogates"][i], rng, distance, name == "ta") for i in range(2)]
        if name != "ta":  # used for the main band only
            for k in ("curve", "image", "landscape_layers"):
                sc.pop(k)
        out.update({f"m1_{name}_{k}": np.asarray(v) for k, v in sc.items()})
        out.update({f"m1_{name}_{k}_half": np.array([h[k] for h in halves], dtype=float) for k in READOUTS})
        if name == "ta":
            out["m1_ta_longest5_avg_half"] = np.array([h["longest5_avg"] for h in halves], dtype=float)
    if out:
        size = longest_loops(np.vstack([conn["pn_ta_z"][None], conn["pn_ta_surrogates"]]))[1]
        out["m1_ta_loop_nodes"], out["m1_ta_loop4_surr"] = np.asarray(size[0]), np.asarray(np.mean(size[1:] == 4))
    return out
