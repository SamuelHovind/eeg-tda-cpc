"""Weighted graph measures of one window's 19-electrode dwPLI^2 graph (Stage 9 comparators). Numpy only.

Conventions are the standard ones of the Brain Connectivity Toolbox (Rubinov & Sporns 2010), as
used in post-arrest connectivity studies (Kustermann et al. 2020; Carrasco-Gomez et al. 2021):

* weights w_ij = clip(dwPLI^2_ij, 0, 1): the debiased estimator can be slightly negative for
  uncoupled pairs; those pairs have no edge.
* clustering coefficient (Onnela et al. 2005, BCT clustering_coef_wu): with w normalized by the
  window's largest weight,
      C_i = sum_{j,h} (w_ij w_ih w_jh)^(1/3) / (k_i (k_i - 1)),   k_i = number of edges of i,
  C_i = 0 if k_i < 2; the window value is the mean over nodes. Invariant to scaling all weights.
* characteristic path length: shortest paths with edge length 1 / w_ij (strong coupling = short),
  then the mean over all pairs with a finite path (BCT charpath, infinite distances excluded).
  Length 1 - w was rejected: at realistic dwPLI^2 every shortest path is then the direct edge and
  the path length equals 1 - mean(w) exactly (checked on synthetic matrices, r = -1.00).
* global efficiency (Latora & Marchiori 2001, BCT efficiency_wei): mean over ordered pairs i != j
  of 1 / shortest path length, with the same edge length 1 / w; a pair without a path adds 0. It is
  the harmonic counterpart of the path length and stays finite when an electrode is isolated.
  Weights are used as they are (already in [0, 1]), not normalized.
"""

from __future__ import annotations

import numpy as np

from eegtda.connectivity.vectorize import edges_to_matrix


def weights(z: np.ndarray, n_channels: int = 19) -> np.ndarray:
    """(C, C) weight matrix from an edge vector: clipped to [0, 1], diagonal 0."""
    z = np.asarray(z, dtype=float)
    if not np.isfinite(z).all():
        raise ValueError(
            "edge vector must be finite (an unusable window cannot have graph measures)"
        )
    return np.clip(edges_to_matrix(z, n_channels), 0.0, 1.0)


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


def characteristic_path_length(w: np.ndarray, d: np.ndarray | None = None) -> float:
    """Mean finite shortest path length over ordered pairs i != j; NaN if no pair is connected."""
    off = _off_diagonal(shortest_paths(w) if d is None else d)
    finite = off[np.isfinite(off)]
    return float(finite.mean()) if finite.size else float("nan")


def log_path_length(w: np.ndarray, d: np.ndarray | None = None) -> float:
    """Natural log of the characteristic path length; NaN if no pair is connected.

    The log is what the comparators use. Path length scales as 1/c when every weight is multiplied
    by c, so on the log scale the overall coupling level is an additive offset: the across-window
    SD of the log (Stage 8) does not grow just because coupling is weak, and the right tail from
    near-zero weights (1/w is large) is compressed.
    """
    pl = characteristic_path_length(w, d)
    return float(np.log(pl)) if np.isfinite(pl) and pl > 0 else float("nan")


def global_efficiency(w: np.ndarray, d: np.ndarray | None = None) -> float:
    """Mean over ordered pairs i != j of 1 / shortest path length (0 where there is no path)."""
    off = _off_diagonal(shortest_paths(w) if d is None else d)
    return float(np.mean(np.where(np.isfinite(off), 1.0 / off, 0.0)))


def window_graph_measures(z: np.ndarray, n_channels: int = 19) -> dict[str, float]:
    w = weights(z, n_channels)
    d = shortest_paths(w)
    return {
        "clustering": clustering_coefficient(w),
        "path_length": characteristic_path_length(w, d),
        "log_path_length": log_path_length(w, d),
        "efficiency": global_efficiency(w, d),
    }
