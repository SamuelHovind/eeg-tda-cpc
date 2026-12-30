"""Weighted graph measures of one window's 19-electrode dwPLI^2 graph .

Conventions are the standard ones of the Brain Connectivity Toolbox (Rubinov & Sporns 2010), as
used in post-arrest connectivity studies (Kustermann et al. 2020; Carrasco-Gomez et al. 2021):

* weights w_ij = clip(dwPLI^2_ij, 0, 1): the debiased estimator can be slightly negative for
  uncoupled pairs; those pairs have no edge.
* clustering coefficient (Onnela et al. 2005, BCT clustering_coef_wu): with w normalized by the
  window's largest weight,
      C_i = sum_{j,h} (w_ij w_ih w_jh)^(1/3) / (k_i (k_i - 1)),   k_i = number of edges of i,
  C_i = 0 if k_i < 2; the window value is the mean over nodes. Invariant to scaling all weights.
* global efficiency (Latora & Marchiori 2001, BCT efficiency_wei): mean over ordered pairs i != j
  of 1 / shortest path length, with the same edge length 1 / w; a pair without a path adds 0.
"""

from __future__ import annotations

import numpy as np

from eegtda.topology.graph_topology import EDGES, N_EDGES, N, edge_ranks


def weights(z: np.ndarray, n_channels: int = N) -> np.ndarray:
    """(C, C) weight matrix from an edge vector: clipped to [0, 1], diagonal 0."""
    z = np.asarray(z, dtype=float)
    if not np.isfinite(z).all():
        raise ValueError(
            "edge vector must be finite (an unusable window cannot have graph measures)"
        )
    w = np.zeros((n_channels, n_channels))
    w[np.triu_indices(n_channels, 1)] = np.clip(z, 0.0, 1.0)
    return w + w.T


def clustering_coefficient(w: np.ndarray) -> float:
    """Mean weighted clustering coefficient (Onnela); 0 for a graph without edges."""
    w = np.asarray(w, dtype=float)
    top = w.max()
    if top <= 0:
        return 0.0
    c = np.cbrt(w / top)
    cyc = np.einsum("ij,jk,ki->i", c, c, c)  # sum_{j,h} c_ij c_jh c_hi, each triangle counted twice
    k = (w > 0).sum(axis=1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ci = np.where(k >= 2, cyc / (k * (k - 1)), 0.0)
    return float(ci.mean())


def shortest_paths(w: np.ndarray) -> np.ndarray:
    """All-pairs shortest path lengths with edge length 1/w (inf where no path); Floyd-Warshall."""
    w = np.asarray(w, dtype=float)
    with np.errstate(divide="ignore"):
        d = np.where(w > 0, 1.0 / np.where(w > 0, w, 1.0), np.inf)
    np.fill_diagonal(d, 0.0)
    for k in range(d.shape[0]):
        d = np.minimum(d, d[:, k, None] + d[None, k, :])
    return d


def _off_diagonal(d: np.ndarray) -> np.ndarray:
    return d[~np.eye(d.shape[0], dtype=bool)]


def global_efficiency(w: np.ndarray) -> float:
    """Mean over ordered pairs i != j of 1 / shortest path length (0 where there is no path)."""
    off = _off_diagonal(shortest_paths(w))
    return float(np.mean(np.where(np.isfinite(off), 1.0 / off, 0.0)))


def fiedler_value(w: np.ndarray) -> float:
    """Second-smallest eigenvalue of the normalised Laplacian: how well connected the graph is."""
    s = np.asarray(w, dtype=float).sum(axis=1)
    d = np.where(s > 0, 1.0 / np.sqrt(np.maximum(s, 1e-300)), 0.0)
    return float(np.linalg.eigvalsh(np.diag((s > 0).astype(float)) - d[:, None] * w * d[None])[1])  # 0 for an electrode without links


def weight_spread(z: np.ndarray) -> list[float]:
    """Coefficient of variation of the links and of the electrode strengths of an edge vector."""
    def cv(v): return float(v.std() / v.mean()) if v.mean() > 0 else 0.0  # noqa: E704
    return [cv(np.clip(np.asarray(z, dtype=float), 0, None)), cv(weights(z).sum(axis=1))]


def modularity(w: np.ndarray) -> float:
    """Newman's modularity Q of the greedy (Clauset-Newman-Moore) partition of a weighted graph."""
    w = np.array(w, dtype=float)
    np.fill_diagonal(w, 0.0)
    m2 = w.sum()
    if m2 <= 0:
        return float("nan")
    e = w / m2  # share of weight between communities; starts with one node each
    a = e.sum(axis=1)
    q = best = float(np.trace(e) - (a**2).sum())
    while len(a) > 1:
        gain = 2.0 * (e - np.outer(a, a))
        gain[e <= 0] = -np.inf  # only connected communities merge
        np.fill_diagonal(gain, -np.inf)
        i, j = np.unravel_index(int(np.argmax(gain)), gain.shape)
        if not np.isfinite(gain[i, j]):
            break
        i, j = min(i, j), max(i, j)
        q += float(gain[i, j])
        best = max(best, q)
        e[i] += e[j]
        e[:, i] += e[:, j]
        a[i] += a[j]
        e, a = np.delete(np.delete(e, j, 0), j, 1), np.delete(a, j)
    return best


DENSITIES = np.linspace(0.05, 0.40, 8)


def clique_features(ranked: np.ndarray) -> np.ndarray:
    """Triangle and 4-clique counts at DENSITIES, and the Betti-0 area, of one ranked vector."""
    order = np.argsort(edge_ranks(ranked))
    tri, k4 = [], []
    for d in DENSITIES:
        e = order[: int(round(d * N_EDGES))]
        a = np.zeros((N, N), dtype=bool)
        a[EDGES[e, 0], EDGES[e, 1]] = True
        a |= a.T
        ai = a.astype(np.int64)
        tri.append(np.trace(ai @ ai @ ai) / 6.0)
        n4 = 0.0
        for i, j in EDGES[e]:
            c = np.flatnonzero(a[i] & a[j])
            if c.size > 1:
                n4 += a[np.ix_(c, c)].sum() / 2.0
        k4.append(n4 / 6.0)
    parent = list(range(N))  # Kruskal: Betti-0 area = sum of the spanning tree's filtration values

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    b0 = 0.0
    for r, k in enumerate(order, start=1):
        ri, rj = find(int(EDGES[k, 0])), find(int(EDGES[k, 1]))
        if ri != rj:
            parent[ri] = rj
            b0 += r / N_EDGES
    return np.array([*tri, *k4, b0])
