"""Within-window connectivity topology (pipeline v2, docs/pipeline_v2.md). Numpy only.

The points are the C electrodes of ONE window; the dissimilarity is d_ij = 1 - clip(W_ij, 0, 1)
for the window's debiased wPLI^2 matrix W. On the clique (flag) complex, an edge enters at its
filtration value and a triangle when its last edge does; nothing above triangles matters for H1.

Two filtrations of the same complex:
  * "norm" (primary): rank / edge-density filtration. Edges enter strongest first and the
    parameter is rho = rank / n_edges in (0, 1]. The coupling level drops out (it is reported as
    `mean_w`), so windows, patients and noise levels are on one scale.
  * "raw": absolute filtration on d in [0, 1]. Keeps the level; the most noise-driven readout in
    the toy simulation, so it is secondary.

Under the rank filtration the null "random edge order" is the same for every window, so its mean
curves are computed once (`rank_null`). Readouts relative to it ("excess") shrink to 0 when the
edge order is dominated by estimation noise: noise attenuates them instead of creating loops.

H0 of a complete filtration is the minimum spanning tree (deaths = MST values), so it is a
classical measure; it is still returned so Stage 9 can use H0/H1 blocks.

Edge ranking (decision `edge_ranking`, the input of the rank filtration):
  * "raw": rank the edge values themselves.
  * "node_residual": convert the edges to normal scores (rank-based, so heavy-tailed or skewed
    dwPLI^2 noise does not matter), remove the best fit of s_ij = a_i + a_j (one level per
    electrode), and rank the residuals.
  * "residual_perm" (2026-11-27): remove the same fit from the dwPLI^2 values themselves (no
    normal scores, so strong edges keep their size), and judge each window against a null made
    from that window's own values shuffled across edges and residualised the same way: exact under
    exchangeable edges for any noise distribution. In the toy it found planted 4-electrode loops
    in 49 % of windows at 6 noise SD (node_residual 10 %, raw 7 %), with false loops at the nominal
    rate. Cost: the null is built per window (topology.perm_null_orders filtrations).
With `distance=True` the fit also has a scalp-distance term (indicators of the distance quartile of
each electrode pair, approximate 2-D 10-20 positions), so smooth distance-dependent coupling
(volume conduction) is removed together with the electrode levels.
Why: if some electrodes have all their couplings raised (a noisy or strong electrode, regional
power, the reference), ranking by a_i + a_j builds threshold-like graphs, which have almost no
loops, so the raw-ranking Betti-1 excess turns negative from electrode strength alone (about -0.7
for electrode levels explaining 20 % of edge variance; -2.3 when they dominate). Residuals carry
no electrode levels, so loops then mean arrangement beyond electrode strength. Residuals are not
exchangeable (each electrode's residuals sum to 0), so the node_residual null is built the same
way from random edge orders: normal scores of a random permutation, residualised. Both nulls are
exact for any continuous noise distribution and computed once. Diagnostics on the raw values:
`node_r2` (share of edge variance explained by electrode levels; about (n-1)/(E-1) = 0.106 for
19 electrodes by chance) and `node_sd` (SD of the electrode levels, dwPLI^2 units).
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from functools import lru_cache
from statistics import NormalDist
from typing import Literal

import numpy as np

from eegtda.topology.landscapes import betti_curve, persistence_landscape

Filtration = Literal["norm", "raw"]
EdgeRanking = Literal["raw", "node_residual", "residual_perm"]
EDGE_RANKINGS: tuple[str, ...] = ("raw", "node_residual", "residual_perm")
RESIDUAL_TERMS: tuple[str, ...] = ("node", "node_distance")  # decision residual_terms
RANKING_TAG = {"raw": "rawrank", "node_residual": "noderes", "residual_perm": "residperm"}

# approximate 2-D scalp positions (unit head radius) in schemas.CHANNELS_1020 order
SCALP_XY = np.array(
    [(-0.30, 0.95), (0.30, 0.95), (-0.80, 0.60), (-0.40, 0.50), (0.00, 0.45), (0.40, 0.50),
     (0.80, 0.60), (-1.00, 0.00), (-0.50, 0.00), (0.00, 0.00), (0.50, 0.00), (1.00, 0.00),
     (-0.80, -0.60), (-0.40, -0.50), (0.00, -0.45), (0.40, -0.50), (0.80, -0.60), (-0.30, -0.95),
     (0.30, -0.95)]
)  # fmt: skip
_TRAPEZOID_NAME = "trapezoid" if hasattr(np, "trapezoid") else "trapz"  # numpy < 2 has only trapz
_trapezoid = getattr(np, _TRAPEZOID_NAME)


# ---- complex -----------------------------------------------------------------------------------
@dataclass(frozen=True)
class FlagComplex:
    """Edges and triangles of the complete graph on n vertices (fixed index order)."""

    n: int
    edges: np.ndarray  # (E, 2), i < j, row-major upper-triangle order
    triangles: np.ndarray  # (T, 3), i < j < k
    tri_edges: np.ndarray  # (T, 3) edge indices of (jk, ik, ij)

    @property
    def n_edges(self) -> int:
        return int(self.edges.shape[0])


@lru_cache(maxsize=8)
def flag_complex(n: int) -> FlagComplex:
    if n < 3:
        raise ValueError("Need at least 3 vertices")
    iu = np.triu_indices(n, k=1)
    edges = np.stack(iu, axis=1)
    eidx = -np.ones((n, n), dtype=np.int64)
    eidx[iu] = np.arange(edges.shape[0])
    tri = np.array([(i, j, k) for i in range(n) for j in range(i + 1, n) for k in range(j + 1, n)])
    tri_edges = np.stack(
        [eidx[tri[:, 1], tri[:, 2]], eidx[tri[:, 0], tri[:, 2]], eidx[tri[:, 0], tri[:, 1]]], 1
    )
    return FlagComplex(n, edges, tri, tri_edges)


def _n_vertices(n_edges: int) -> int:
    n = int(round((1 + np.sqrt(1 + 8 * n_edges)) / 2))
    if n * (n - 1) // 2 != n_edges:
        raise ValueError(f"{n_edges} is not the edge count of a complete graph")
    return n


# ---- electrode (node) levels ---------------------------------------------------------------------
@lru_cache(maxsize=8)
def _node_design(n: int, distance: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Design X of s_ij = a_i + a_j [+ b_q(ij)] over the upper-triangle edges, and its
    pseudo-inverse. X'X = (n - 2) I + J is invertible for n >= 3, so the node fit is unique (no
    intercept needed). With distance: indicators of the electrode-distance quartile q of each pair
    (the first quartile dropped: the node columns already span the constant)."""
    cx = flag_complex(n)
    x = np.zeros((cx.n_edges, n))
    x[np.arange(cx.n_edges), cx.edges[:, 0]] = 1.0
    x[np.arange(cx.n_edges), cx.edges[:, 1]] = 1.0
    if distance:
        if n != SCALP_XY.shape[0]:
            raise ValueError(f"the distance term needs the {SCALP_XY.shape[0]} 10-20 electrodes")
        d = np.linalg.norm(SCALP_XY[cx.edges[:, 0]] - SCALP_XY[cx.edges[:, 1]], axis=1)
        q = np.searchsorted(np.quantile(d, [0.25, 0.5, 0.75]), d, side="right")
        x = np.hstack([x, (q[:, None] == np.arange(1, 4)[None, :]).astype(float)])
    return x, np.linalg.pinv(x)


def residual(z: np.ndarray, distance: bool = False) -> np.ndarray:
    """z minus its least-squares fit by electrode levels (and the distance term)."""
    z = np.asarray(z, dtype=float)
    x, pinv = _node_design(_n_vertices(z.size), distance)
    return z - x @ (pinv @ z)


@lru_cache(maxsize=8)
def _normal_scores(n_edges: int) -> np.ndarray:
    nd = NormalDist()
    return np.array([nd.inv_cdf((k + 1) / (n_edges + 1)) for k in range(n_edges)])


def node_r2_chance(n: int) -> float:
    """Expected node_r2 for exchangeable edges: (n - 1) / (E - 1), the n electrode levels minus the
    mean they contain (each row of the design sums to 2), over E - 1 degrees of freedom."""
    return (n - 1) / (n * (n - 1) // 2 - 1)


def node_fit(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(levels a (n,), residual z - (a_i + a_j) (E,), R^2 against the mean) of one edge vector."""
    z = np.asarray(z, dtype=float)
    x, pinv = _node_design(_n_vertices(z.size))
    a = pinv @ z
    resid = z - x @ a
    ss = float(np.sum((z - z.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss if ss > 0 else float("nan")
    return a, resid, r2


def ranking_input(z: np.ndarray, ranking: str = "raw", distance: bool = False) -> np.ndarray:
    """What the rank filtration ranks: z itself; the residual of its normal scores
    (node_residual); or the residual of the values themselves (residual_perm)."""
    z = np.asarray(z, dtype=float)
    if ranking == "raw":
        return z
    if ranking == "node_residual":
        s = np.empty(z.size)
        s[np.argsort(z, kind="stable")] = _normal_scores(z.size)
        return residual(s, distance)
    if ranking == "residual_perm":
        return residual(z, distance)
    raise ValueError(f"unknown edge_ranking {ranking!r}; options {EDGE_RANKINGS}")


# ---- filtrations -------------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _tie_order(n_edges: int) -> np.ndarray:
    """A fixed pseudo-random order of n_edges edges, the tie-break key of the rank filtration."""
    return np.random.default_rng(20261214).permutation(n_edges)


def edge_filtration(z: np.ndarray, kind: Filtration = "norm") -> np.ndarray:
    """Filtration value of each edge from an edge vector z (upper-triangle connectivity).

    norm: rank of -z (strongest first), divided by the number of edges. Ties (in practice exact
          zeros, where the debiased estimator's denominator vanishes) are broken by a fixed
          pseudo-random edge order (`_tie_order`), not by edge index: index order follows the
          electrode order and so would give tied edges a spatial pattern.
    raw:  1 - clip(z, 0, 1).
    """
    z = np.asarray(z, dtype=float)
    if z.ndim != 1 or not np.all(np.isfinite(z)):
        raise ValueError("z must be a finite 1-d edge vector")
    if kind == "raw":
        return 1.0 - np.clip(z, 0.0, 1.0)
    if kind == "norm":
        order = np.lexsort((_tie_order(z.size), -z))
        f = np.empty(z.size)
        f[order] = np.arange(1, z.size + 1) / z.size
        return f
    raise ValueError(f"unknown filtration {kind!r}")


# ---- persistence (H0, H1) ------------------------------------------------------------------------
def flag_persistence(f_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(H0, H1) diagrams of the clique complex of a complete graph with edge values f_edges.

    Vertices enter at 0. H0 by union-find (deaths = MST edge values; the essential class has
    death inf). H1 by mod-2 reduction of the edge-triangle boundary matrix, columns as Python-int
    bitsets over edge positions. Zero-length bars are dropped. For a complete graph every H1 class
    dies, so H1 has no infinite bars.
    """
    f = np.asarray(f_edges, dtype=float)
    cx = flag_complex(_n_vertices(f.size))
    order = np.argsort(f, kind="stable")  # edge position -> edge index
    pos = np.empty(f.size, dtype=np.int64)
    pos[order] = np.arange(f.size)

    parent = list(range(cx.n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    h0 = []
    for e in order:
        a, b = find(int(cx.edges[e, 0])), find(int(cx.edges[e, 1]))
        if a != b:
            parent[a] = b
            if f[e] > 0:
                h0.append((0.0, f[e]))
    h0.append((0.0, np.inf))

    tri_pos = pos[cx.tri_edges]  # (T, 3)
    f_tri = f[cx.tri_edges].max(axis=1)
    # triangles ordered by value, then by the position of their last edge, then lexicographically
    t_order = np.lexsort((np.arange(f_tri.size), tri_pos.max(axis=1), f_tri))
    pivots: dict[int, int] = {}
    h1 = []
    for t in t_order:
        p = tri_pos[t]
        col = (1 << int(p[0])) ^ (1 << int(p[1])) ^ (1 << int(p[2]))
        while col:
            low = col.bit_length() - 1
            other = pivots.get(low)
            if other is None:
                pivots[low] = col
                birth, death = f[order[low]], f_tri[t]
                if death > birth:
                    h1.append((birth, death))
                break
            col ^= other
    dg1 = np.array(h1, dtype=float).reshape(-1, 2)
    return np.array(h0, dtype=float), dg1


# ---- persistent Laplacian (exploratory) -----------------------------------------------------------
@lru_cache(maxsize=8)
def _boundaries(n: int) -> tuple[np.ndarray, np.ndarray]:
    cx = flag_complex(n)
    b1 = np.zeros((n, cx.n_edges))
    b1[cx.edges[:, 0], np.arange(cx.n_edges)] = -1.0
    b1[cx.edges[:, 1], np.arange(cx.n_edges)] = 1.0
    b2 = np.zeros((cx.n_edges, cx.triangles.shape[0]))
    cols = np.arange(cx.triangles.shape[0])
    b2[cx.tri_edges[:, 0], cols] = 1.0  # jk
    b2[cx.tri_edges[:, 1], cols] = -1.0  # ik
    b2[cx.tri_edges[:, 2], cols] = 1.0  # ij
    return b1, b2


def persistent_laplacian_1(f_edges: np.ndarray, a: float, b: float) -> np.ndarray:
    """Eigenvalues of the first persistent Laplacian Delta_1^{K_a, K_b} (K_t = sublevel complex).

    Up part = generalized Schur complement of the up-Laplacian of K_b onto the edges of K_a
    (Memoli, Wan & Wang 2022); down part = B1^T B1 restricted to the edges of K_a. Its nullity is
    the persistent Betti number beta_1^{a,b}.
    """
    if not b >= a:
        raise ValueError("need b >= a")
    f = np.asarray(f_edges, dtype=float)
    n = _n_vertices(f.size)
    cx = flag_complex(n)
    b1, b2 = _boundaries(n)
    f_tri = f[cx.tri_edges].max(axis=1)
    e_k, e_l, t_l = f <= a, f <= b, f_tri <= b
    if not e_k.any():
        return np.zeros(0)
    down = b1[:, e_k].T @ b1[:, e_k]
    up_l = b2[np.ix_(e_l, t_l)]
    up_l = up_l @ up_l.T
    in_k = e_k[e_l]
    up = up_l[np.ix_(in_k, in_k)]
    if (~in_k).any():
        cross = up_l[np.ix_(in_k, ~in_k)]
        up = up - cross @ np.linalg.pinv(up_l[np.ix_(~in_k, ~in_k)], rcond=1e-10) @ cross.T
    return np.linalg.eigvalsh(up + down)


def pl_summary(f_edges: np.ndarray, a: float, b: float, tol: float = 1e-8) -> tuple[float, int]:
    """(smallest positive eigenvalue, nullity) of Delta_1^{a,b}; (0.0, 0) if no positive one."""
    ev = persistent_laplacian_1(f_edges, a, b)
    pos = ev[ev > tol]
    return (float(pos.min()) if pos.size else 0.0), int((ev <= tol).sum())


# ---- per-window readouts ----------------------------------------------------------------------------
def max_persistence(dgm: np.ndarray) -> float:
    d = np.asarray(dgm, dtype=float).reshape(-1, 2)
    d = d[np.isfinite(d[:, 1])]
    return float((d[:, 1] - d[:, 0]).max()) if d.size else 0.0


def window_curves(
    z: np.ndarray, grid: np.ndarray, n_levels: int, kind: Filtration
) -> dict[str, np.ndarray]:
    """Betti curves (1, G) and landscapes (L, G) for H0 and H1 of one window."""
    h0, h1 = flag_persistence(edge_filtration(z, kind))
    return {
        "betti_h0": betti_curve(h0, grid)[None, :],
        "betti_h1": betti_curve(h1, grid)[None, :],
        "landscape_h0": persistence_landscape(h0, grid, n_levels),
        "landscape_h1": persistence_landscape(h1, grid, n_levels),
        "_h1": h1,
    }


@dataclass(frozen=True)
class RankNull:
    """Random-edge-order null of the rank filtration on n vertices (same for every window)."""

    grid: np.ndarray
    curves: dict[str, np.ndarray]  # mean curve per key of `window_curves`
    max_pers_h1_q95: float
    n_orders: int
    ranking: str = "raw"  # the edge ranking this null belongs to (and readouts against it use)
    distance: bool = False  # residual fit includes the scalp-distance term
    per_window: bool = False  # residual_perm: a template; the null is built from each window
    seed: int = 0


def null_from_ranked(
    ranked: list[np.ndarray] | np.ndarray,
    grid: np.ndarray,
    n_levels: int,
    ranking: str,
    distance: bool = False,
    h1_only: bool = False,
) -> RankNull:
    """Null from already-ranked vectors (random orders, shuffled windows or surrogates, each passed
    through `ranking_input`): mean curves and the 95th percentile of the longest H1 bar."""
    grid = np.asarray(grid, dtype=float)
    acc: dict[str, np.ndarray] = {}
    longest = []
    for v in ranked:
        if h1_only:
            _, h1 = flag_persistence(edge_filtration(v, "norm"))
            c = {"betti_h1": betti_curve(h1, grid)[None, :]}
        else:
            c = window_curves(v, grid, n_levels, "norm")
            h1 = c.pop("_h1")
        longest.append(max_persistence(h1))
        for k, val in c.items():
            acc[k] = acc.get(k, 0.0) + val
    m = len(longest)
    if m == 0:
        raise ValueError("no null samples")
    return RankNull(
        grid, {k: val / m for k, val in acc.items()}, float(np.quantile(longest, 0.95)), m,
        ranking, distance,
    )  # fmt: skip


def rank_null(
    n: int,
    grid: np.ndarray,
    n_levels: int,
    n_orders: int = 2000,
    seed: int = 20261124,
    ranking: str = "raw",
    distance: bool = False,
) -> RankNull:
    """Mean curves and the 95th percentile of the longest H1 bar over random edge orders, passed
    through the same edge ranking as the data (`ranking_input`). For residual_perm, which needs a
    null per window, this returns a template (`per_window`) that `resolve_null` fills in."""
    if ranking not in EDGE_RANKINGS:
        raise ValueError(f"unknown edge_ranking {ranking!r}; options {EDGE_RANKINGS}")
    grid = np.asarray(grid, dtype=float)
    if ranking == "residual_perm":
        return RankNull(grid, {}, float("nan"), n_orders, ranking, distance, True, seed)
    rng = np.random.default_rng(seed)
    n_edges = n * (n - 1) // 2
    ranked = (
        ranking_input(rng.permutation(n_edges).astype(float), ranking, distance)
        for _ in range(n_orders)
    )
    return null_from_ranked(list(ranked), grid, n_levels, ranking, distance)


def perm_null(
    z: np.ndarray,
    grid: np.ndarray,
    n_levels: int,
    n_perm: int,
    rng: np.random.Generator,
    distance: bool = False,
    h1_only: bool = False,
) -> RankNull:
    """residual_perm null of one edge vector: its residuals shuffled across edges, residualised
    again. Shuffling the residuals, not the raw values, keeps electrode-level variance out of the
    null (simulation, skewed noise plus electrode levels, 100 shuffles: 6.5-8 % windows with a bar
    above the null, against 10-13 % when the raw values are shuffled)."""
    z = residual(np.asarray(z, dtype=float), distance)
    ranked = [residual(rng.permutation(z), distance) for _ in range(n_perm)]
    return null_from_ranked(ranked, grid, n_levels, "residual_perm", distance, h1_only)


def _vector_seed(z: np.ndarray, seed: int) -> int:
    return (zlib.crc32(np.ascontiguousarray(z, dtype=np.float64).tobytes()) ^ int(seed)) & 0xFFFFFFFF


def resolve_null(null: RankNull, z: np.ndarray, n_levels: int) -> RankNull:
    """The null to judge edge vector z against: `null` itself, or for a per-window template the
    shuffle null of z (seeded by z's bytes, so the same window always gets the same null)."""
    if not null.per_window:
        return null
    rng = np.random.default_rng(_vector_seed(z, null.seed))
    return perm_null(z, null.grid, n_levels, null.n_orders, rng, null.distance)


def window_readouts(
    z: np.ndarray,
    grid: np.ndarray,
    n_levels: int,
    null: RankNull,
    pl_pairs: tuple[tuple[float, float], ...] = (),
) -> dict[str, np.ndarray]:
    """All Stage 4 readouts of one window's edge vector z.

    The rank filtration ranks `ranking_input(z, null.ranking, null.distance)` and is judged against
    `null` (for residual_perm: this window's own shuffle null); the absolute ("raw") filtration and
    mean_w always use z. node_r2 / node_sd: electrode-level diagnostics of z. The other rankings
    and nulls are in topology/candidates.py.

    Curves: `{betti|landscape}_h{0|1}_{norm|raw}` and `..._norm_excess` (minus the null mean).
    Scalars (0-d arrays): mean_w, auc_excess_h1 (area under the excess Betti-1 curve, rank
    filtration), max_pers_h1 (longest H1 bar, rank), n_bars_above_null (H1 bars longer than the
    null's 95th percentile of the longest bar), max_pers_h1_raw, and per persistent-Laplacian pair
    pl_lambda_{a}_{b} / pl_nullity_{a}_{b} (rank filtration).
    """
    grid = np.asarray(grid, dtype=float)
    if not np.array_equal(grid, null.grid):
        raise ValueError("null was computed on a different grid")
    out: dict[str, np.ndarray] = {}
    ranked = ranking_input(z, null.ranking, null.distance)
    null = resolve_null(null, z, n_levels)
    norm = window_curves(ranked, grid, n_levels, "norm")
    h1 = norm.pop("_h1")
    raw = window_curves(z, grid, n_levels, "raw")
    h1_raw = raw.pop("_h1")
    for k, v in norm.items():
        out[f"{k}_norm"] = v
        out[f"{k}_norm_excess"] = v - null.curves[k]
    for k, v in raw.items():
        out[f"{k}_raw"] = v
    pers = (h1[:, 1] - h1[:, 0]) if h1.size else np.zeros(0)
    out["mean_w"] = np.array(float(np.mean(z)))
    out["auc_excess_h1"] = np.array(float(_trapezoid(out["betti_h1_norm_excess"][0], grid)))
    out["max_pers_h1"] = np.array(float(pers.max()) if pers.size else 0.0)
    out["n_bars_above_null"] = np.array(float((pers > null.max_pers_h1_q95).sum()))
    out["max_pers_h1_raw"] = np.array(max_persistence(h1_raw))
    levels, _, r2 = node_fit(z)
    out["node_r2"] = np.array(r2)
    out["node_sd"] = np.array(float(np.std(levels)))
    if pl_pairs:
        f = edge_filtration(ranked, "norm")
        for a, b in pl_pairs:
            lam, nul = pl_summary(f, a, b)
            tag = f"{a:g}_{b:g}"
            out[f"pl_lambda_{tag}"] = np.array(lam)
            out[f"pl_nullity_{tag}"] = np.array(float(nul))
    return out


# ---- patient level ------------------------------------------------------------------------------------
def select_windows(n_available: int, n_windows: int, rng: np.random.Generator) -> np.ndarray | None:
    """Exactly `n_windows` window indices (sorted), or None if the patient has fewer."""
    if n_windows < 1:
        raise ValueError("n_windows must be >= 1")
    if n_available < n_windows:
        return None
    return np.sort(rng.choice(n_available, size=n_windows, replace=False))


SCALARS_FOR_NOISE = ("mean_w", "auc_excess_h1", "max_pers_h1", "n_bars_above_null")


def patient_graph_topology(
    z: np.ndarray,
    grid: np.ndarray,
    n_levels: int,
    null: RankNull,
    pl_pairs: tuple[tuple[float, float], ...] = (),
    halves: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Patient readouts from the selected windows' edge vectors z (n_windows, E).

    `null` fixes the edge ranking (decisions `edge_ranking`, `residual_terms`); the candidate
    rankings, nulls and aggregations for the pilot are in topology/candidates.py.

    * curves: mean over windows, keys as in `window_readouts` (Stage 9 contract).
    * static: curves of the patient's mean matrix, variant `static` (and `static_excess`).
    * scalar_{name}: mean over windows; window_{name}: the per-window values (for Stage 5/6).
    * with halves (n_windows, 2, E) from first/second-half sub-epochs: noise_var_{name}, the estimated
      estimation-noise variance of ONE full-window value, mean over windows, from
      Var(full) ~ Var(half1 - half2) / 4 (each half has half the sub-epochs; approximate for
      nonlinear readouts).
    """
    z = np.atleast_2d(np.asarray(z, dtype=float))
    if z.shape[0] < 1:
        raise ValueError("no windows")
    per = [window_readouts(row, grid, n_levels, null, pl_pairs) for row in z]
    out: dict[str, np.ndarray] = {}
    for k in per[0]:
        stack = np.stack([p[k] for p in per])
        if k.startswith(("betti_", "landscape_")):
            out[k] = stack.mean(axis=0)
        else:
            out[f"scalar_{k}"] = np.array(stack.mean())
            out[f"window_{k}"] = stack.astype(float)
    static = window_readouts(z.mean(axis=0), grid, n_levels, null, ())
    for k, v in static.items():
        if k.startswith(("betti_", "landscape_")):
            base, _, rest = k.partition("_norm")
            if rest == "_excess":
                out[f"{base}_norm_static_excess"] = v
            elif k.endswith(("_norm", "_raw")):
                out[f"{k}_static"] = v
    if halves is not None:
        halves = np.asarray(halves, dtype=float)
        if halves.shape != (z.shape[0], 2, z.shape[1]):
            raise ValueError(
                f"halves must have shape {(z.shape[0], 2, z.shape[1])}, got {halves.shape}"
            )
        for name in SCALARS_FOR_NOISE:
            a = np.array([float(window_readouts(h[0], grid, n_levels, null)[name]) for h in halves])
            b = np.array([float(window_readouts(h[1], grid, n_levels, null)[name]) for h in halves])
            out[f"noise_var_{name}"] = np.array(float(np.mean((a - b) ** 2) / 4.0))
    out["n_windows"] = np.array(z.shape[0])
    return out
