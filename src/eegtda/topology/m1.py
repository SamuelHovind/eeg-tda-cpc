"""Milestone 1 readouts (2026-12-21) on the pooled patient network (connectivity/pooled.py).

Candidates: ranking residual_perm with or without the electrode-distance terms, x readout
  maxlog  longest H1 bar scored as log(death / birth) in rank (edge-density) units, as the excess
          over the median of the patient's balanced surrogates. A loop born early, among the
          strongest edges, is rare by chance and scores high; death - birth would score a bar from
          0.05 to 0.15 the same as one from 0.45 to 0.55 (log ratio 1.10 vs 0.20).
  bars    number of H1 bars whose log ratio exceeds the surrogates' upper 5 % threshold for maxlog
          (`thresholds`); bars >= 1 is the same event as "maxlog significant at 5 %".
Benchmark (not a candidate): area, the total H1 persistence minus the surrogates' mean, which the
Euler identity ties to clique counts (formalisation Theorem 7.4).
Surrogate-as-data: each surrogate scored against the others gives the null's own false-positive
rate (calibration gate, both tails).
"""

from __future__ import annotations

import numpy as np

from eegtda.topology.graph_topology import edge_filtration, flag_persistence, ranking_input

M1_RANKINGS = {"residperm": ("residual_perm", False), "residperm_dist": ("residual_perm", True)}
M1_READOUTS = ("maxlog", "bars")


def thresholds(vals: np.ndarray, alpha: float = 0.05, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(upper, lower) order-statistic thresholds of n null values: a value above `upper` (below
    `lower`) has a rank p-value (1 + #null at least as extreme) / (n + 1) <= alpha. Sample
    quantiles of a few dozen draws would give tails of about 7 % at a nominal 5 %."""
    v = np.sort(np.asarray(vals, dtype=float), axis=axis)
    n = v.shape[axis]
    k = max(1, int(np.floor(alpha * (n + 1))))
    return np.take(v, n - k, axis=axis), np.take(v, k - 1, axis=axis)


def h1(v: np.ndarray) -> np.ndarray:
    """(n, 2) H1 bars of the rank filtration of v, in edge-density units (birth >= 1/E)."""
    _, d1 = flag_persistence(edge_filtration(np.asarray(v, dtype=float), "norm"))
    return np.asarray(d1, dtype=float).reshape(-1, 2)


def log_ratios(dgm: np.ndarray) -> np.ndarray:
    return np.log(dgm[:, 1] / dgm[:, 0]) if dgm.size else np.zeros(0)


def summary(v: np.ndarray) -> tuple[float, float, np.ndarray]:
    """(maxlog, total persistence, log ratios) of one ranked vector."""
    d = h1(v)
    lr = log_ratios(d)
    return (float(lr.max()) if lr.size else 0.0), float((d[:, 1] - d[:, 0]).sum()), lr


def score(z: np.ndarray, surrogates: np.ndarray, ranking: str, distance: bool) -> dict[str, float | np.ndarray]:
    """Readouts of one network against its surrogates, plus the surrogate-as-data values."""
    m0, a0, lr0 = summary(ranking_input(z, ranking, distance))
    s = [summary(ranking_input(v, ranking, distance)) for v in np.asarray(surrogates, dtype=float)]
    sm = np.array([x[0] for x in s])
    sa = np.array([x[1] for x in s])
    q95 = float(thresholds(sm)[0])
    n = sm.size
    # leave-one-out: surrogate j against the others (its excess and whether it clears their q95)
    loo_excess = np.empty(n)
    loo_above = np.empty(n, dtype=bool)
    loo_below = np.empty(n, dtype=bool)
    for j in range(n):
        rest = np.delete(sm, j)
        loo_excess[j] = sm[j] - np.median(rest)
        hi, lo = thresholds(rest)
        loo_above[j], loo_below[j] = sm[j] > hi, sm[j] < lo
    return {
        "maxlog": m0 - float(np.median(sm)), "maxlog_raw": m0,
        "bars": float(np.sum(lr0 > q95)),
        "p_upper": (1 + np.sum(sm >= m0)) / (n + 1), "p_lower": (1 + np.sum(sm <= m0)) / (n + 1),
        "area": a0 - float(sa.mean()),
        "surr_maxlog": sm, "loo_excess": loo_excess, "loo_above": loo_above, "loo_below": loo_below,
    }  # fmt: skip


def plant_ring(z: np.ndarray, nodes: list[int], strength: float) -> np.ndarray:
    """z with `strength` added to the edges of the chordless cycle through `nodes` (in order)."""
    n = int(round((1 + np.sqrt(1 + 8 * z.size)) / 2))
    iu = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(*np.triu_indices(n, k=1)))}
    out = np.array(z, dtype=float)
    for a, b in zip(nodes, nodes[1:] + nodes[:1]):
        out[iu[(min(a, b), max(a, b))]] += strength
    return out


def patient_readouts(conn: dict[str, np.ndarray], bands: tuple[str, ...] = ("ta", "theta", "alpha")
                     ) -> dict[str, np.ndarray]:  # fmt: skip
    """m1_* arrays for Stage 4 from Stage 3's pn_* arrays (empty if there is no pooled network).
    Keys m1_{band}_{tag}_{field}; halves as m1_{band}_{tag}_half_{maxlog|bars} (2,)."""
    out: dict[str, np.ndarray] = {}
    for band in bands:
        if f"pn_{band}_z" not in conn:
            continue
        z = np.asarray(conn[f"pn_{band}_z"], dtype=float)
        sv = np.asarray(conn[f"pn_{band}_surrogates"], dtype=float)
        hz = np.asarray(conn[f"pn_{band}_halves"], dtype=float)
        hs = np.asarray(conn[f"pn_{band}_half_surrogates"], dtype=float)
        for tag, (ranking, dist) in M1_RANKINGS.items():
            sc = score(z, sv, ranking, dist)
            for k, v in sc.items():
                out[f"m1_{band}_{tag}_{k}"] = np.asarray(v)
            halves = [score(hz[i], hs[i], ranking, dist) for i in range(2)]
            for k in ("maxlog", "bars"):
                out[f"m1_{band}_{tag}_half_{k}"] = np.array([h[k] for h in halves], dtype=float)
    return out
