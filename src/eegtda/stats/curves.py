"""Compare CPC groups as WHOLES: mean persistence landscapes / Betti curves per group, patient-level
bootstrap bands, and a simultaneous (family-wise) permutation test that says WHERE on the
filtration scale groups differ, not only whether they do.

Everything is patient-level: one curve per patient (already averaged over subsamples), so the
patient is the unit of inference. Permutations never cross `strata` (sex / hardware layout), so a
difference cannot be manufactured by the mix of strata alone.

The simultaneous test uses the max-|t| (Westfall-Young) construction: the observed t at every
(level, grid point) is compared with the permutation distribution of the MAXIMUM |t| over the whole
curve, which controls the family-wise error over all grid points without assuming smoothness.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np


def _as_3d(curve: np.ndarray) -> np.ndarray:
    curve = np.asarray(curve, dtype=float)
    if curve.ndim == 2:
        return curve[:, None, :]
    if curve.ndim != 3:
        raise ValueError("curve must be (n, G) or (n, L, G)")
    return curve


def permutation_chunks(
    y: np.ndarray, strata: np.ndarray | None, n_perm: int, rng: np.random.Generator, chunk: int = 500
) -> Iterator[np.ndarray]:
    """Yield (c, n) arrays of y permuted WITHIN strata, c <= chunk, n_perm rows in total."""
    y = np.asarray(y)
    n = y.shape[0]
    groups = (
        [np.arange(n)]
        if strata is None
        else [np.flatnonzero(strata == s) for s in np.unique(strata.astype(str))]
    )
    done = 0
    while done < n_perm:
        c = min(chunk, n_perm - done)
        out = np.empty((c, n), dtype=y.dtype)
        for idx in groups:
            out[:, idx] = rng.permuted(np.tile(y[idx], (c, 1)), axis=1)
        yield out
        done += c


def group_labels(cpc: np.ndarray, groups: Mapping[str, Sequence[int]]) -> dict[str, np.ndarray]:
    """{name: boolean mask} for named unions of CPC categories, e.g. {'CPC 1-2': [1, 2]}."""
    cpc = np.asarray(cpc)
    return {name: np.isin(cpc, list(cats)) for name, cats in groups.items()}


def group_mean_curves(curve: np.ndarray, masks: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Mean curve (L, G) per group."""
    x = _as_3d(curve)
    out = {}
    for name, m in masks.items():
        if not np.any(m):
            raise ValueError(f"Group {name!r} is empty")
        out[name] = x[m].mean(axis=0)
    return out


def bootstrap_bands(
    curve: np.ndarray,
    masks: Mapping[str, np.ndarray],
    n_bootstrap: int,
    alpha: float,
    rng: np.random.Generator,
) -> dict[str, dict[str, np.ndarray]]:
    """Pointwise percentile bands of each group's mean curve, resampling PATIENTS within group.

    Pointwise (not simultaneous) bands: they show uncertainty of each group's mean, while the
    simultaneous test in `curve_association_test` is what supports a claim about where groups differ.
    """
    x = _as_3d(curve)
    n_levels, n_grid = x.shape[1:]
    out: dict[str, dict[str, np.ndarray]] = {}
    for name, m in masks.items():
        xg = x[m].reshape(int(m.sum()), -1)
        ng = xg.shape[0]
        if ng < 2:
            raise ValueError(f"Group {name!r} needs at least 2 patients for a bootstrap")
        means = np.empty((n_bootstrap, xg.shape[1]))
        for start in range(0, n_bootstrap, 500):
            c = min(500, n_bootstrap - start)
            counts = rng.multinomial(ng, np.full(ng, 1.0 / ng), size=c)
            means[start : start + c] = counts @ xg / ng
        lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2], axis=0)
        out[name] = {
            "mean": xg.mean(axis=0).reshape(n_levels, n_grid),
            "lo": lo.reshape(n_levels, n_grid),
            "hi": hi.reshape(n_levels, n_grid),
            "n": np.array(ng),
        }
    return out


def difference_curve(curve: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    """mean(group A) - mean(group B), shape (L, G)."""
    x = _as_3d(curve)
    return x[mask_a].mean(axis=0) - x[mask_b].mean(axis=0)


def _scale_intervals(sig: np.ndarray, grid: np.ndarray | None) -> list[dict[str, Any]]:
    """Contiguous significant stretches per level, as filtration-scale intervals."""
    out = []
    for lvl in range(sig.shape[0]):
        row = sig[lvl]
        i = 0
        while i < row.size:
            if row[i]:
                j = i
                while j + 1 < row.size and row[j + 1]:
                    j += 1
                out.append(
                    {
                        "level": lvl + 1,
                        "start": float(grid[i]) if grid is not None else i,
                        "stop": float(grid[j]) if grid is not None else j,
                    }
                )
                i = j + 1
            else:
                i += 1
    return out


def curve_association_test(
    curve: np.ndarray,
    y: np.ndarray,
    strata: np.ndarray | None,
    n_permutations: int,
    alpha: float,
    rng: np.random.Generator,
    grid: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Where do curves covary with y? Simultaneous max-|t| permutation test.

    y is a binary contrast (0/1) or an ordinal score (CPC 1-5: a linear trend). At each
    (level, grid point) the statistic is the t of the correlation between curve value and y. The
    permutation distribution of max |t| over the whole curve (labels shuffled within strata) gives
    family-wise adjusted p-values and the critical value `t_crit`.

    Returns arrays shaped (L, G): ``r`` (correlation), ``t``, ``p_adj`` and ``significant``;
    scalar ``p_global`` (does ANY scale differ) and ``t_crit``; ``intervals`` (significant
    stretches on the filtration grid). Grid points where every patient has the same value
    (e.g. beyond the last bar) carry no information and get t = 0.
    """
    x = _as_3d(curve)
    y = np.asarray(y, dtype=float)
    strata_arr = None if strata is None else np.asarray(strata)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        x, y = x[mask], y[mask]
        strata_arr = None if strata_arr is None else strata_arr[mask]
    n, n_levels, n_grid = x.shape
    if n < 6:
        raise ValueError("Too few patients for a permutation test")
    if np.ptp(y) == 0:
        raise ValueError("y has no variation")
    xf = x.reshape(n, -1)
    sd = xf.std(axis=0, ddof=1)
    live = sd > 1e-12 * max(1.0, float(np.abs(xf).max()))
    xs = np.zeros_like(xf)
    xs[:, live] = (xf[:, live] - xf[:, live].mean(axis=0)) / sd[live]
    zy = (y - y.mean()) / y.std(ddof=1)

    def to_t(r: np.ndarray) -> np.ndarray:
        r = np.clip(r, -0.999999, 0.999999)
        return r * np.sqrt((n - 2) / (1 - r**2))

    r_obs = (zy @ xs) / (n - 1)
    t_obs = to_t(r_obs)
    max_null = np.empty(n_permutations)
    row = 0
    for yp in permutation_chunks(y, strata_arr, n_permutations, rng):
        zp = (yp - y.mean()) / y.std(ddof=1)
        t = to_t((zp @ xs) / (n - 1))
        max_null[row : row + len(yp)] = np.abs(t).max(axis=1)
        row += len(yp)
    abs_t = np.abs(t_obs)
    ge = (max_null[None, :] >= abs_t[:, None]).sum(axis=1)  # (F,) permutations at least as extreme
    p_adj = (1 + ge) / (n_permutations + 1)
    p_adj[~live] = 1.0
    t_crit = float(np.quantile(max_null, 1 - alpha))
    sig = (abs_t > t_crit) & live
    shape = (n_levels, n_grid)
    return {
        "r": r_obs.reshape(shape),
        "t": t_obs.reshape(shape),
        "p_adj": p_adj.reshape(shape),
        "significant": sig.reshape(shape),
        "p_global": float((1 + (max_null >= abs_t.max()).sum()) / (n_permutations + 1)),
        "t_crit": t_crit,
        "n": int(n),
        "n_permutations": int(n_permutations),
        "intervals": _scale_intervals(sig.reshape(shape), grid),
    }


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values for a named family."""
    names = sorted(pvalues, key=lambda k: pvalues[k])
    m = len(names)
    adj: dict[str, float] = {}
    running = 0.0
    for i, name in enumerate(names):
        running = max(running, min(1.0, (m - i) * pvalues[name]))
        adj[name] = running
    return adj
