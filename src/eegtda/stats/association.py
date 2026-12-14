"""Primary test: does the readout change across the ordered outcome groups? (pipeline v2)

Model, per patient i and per column g of Y (one column for a scalar readout, one per grid point for
a curve):  Y_ig = a_g + b_g * group_i + Z_i' c_g + e_ig, with group = 0 / 1 / 2 for CPC 1-2 / 3 / 4-5
(or 0 / 1 for a binary contrast). The statistic is the t of b_g.

p-values by Freedman-Lane permutation (Anderson and Legendre 1999; Winkler et al. 2014): fit the
reduced model Y ~ Z, permute its residuals across patients within strata (hardware layout x sex),
add them back to the reduced fit and recompute t. This keeps the covariates' relation to Y and is
the best-calibrated permutation scheme when covariates correlate with the outcome. Two-sided.
For a curve the family-wise threshold is the (1 - alpha) quantile of max_g |t*_g| over
permutations: densities above it are significant with the family-wise error controlled, and
b_g +- threshold x se_g is a simultaneous band.

Effect size: b divided by the readout's SD (a trend per group step in SD units, or the adjusted
group difference for a binary contrast), with a percentile bootstrap CI over patients resampled
within groups.
"""

from __future__ import annotations

import numpy as np


def design(group: np.ndarray, z: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """(full, reduced) designs: [1, group, Z] and [1, Z]; constant Z columns dropped."""
    n = group.size
    z = np.zeros((n, 0)) if z is None else np.asarray(z, dtype=float).reshape(n, -1)
    z = z[:, z.std(axis=0) > 1e-12] if z.shape[1] else z
    one = np.ones((n, 1))
    return np.hstack([one, group.reshape(-1, 1).astype(float), z]), np.hstack([one, z])


class _OLS:
    """Least squares with a fixed design, reused across permutations."""

    def __init__(self, x: np.ndarray) -> None:
        self.x = x
        self.xtx_inv = np.linalg.pinv(x.T @ x)
        self.h = self.xtx_inv @ x.T
        self.dof = max(x.shape[0] - x.shape[1], 1)

    def t_stats(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(coef, se, t) of column 1 of the design for every column of y (n, G)."""
        coef = self.h @ y
        resid = y - self.x @ coef
        se = np.sqrt((resid**2).sum(axis=0) / self.dof * self.xtx_inv[1, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(se > 1e-12, coef[1] / se, 0.0)
        return coef[1], se, t


def _t_stats(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _OLS(x).t_stats(y)


def permute_within(strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """An index permutation that only moves patients within their stratum."""
    idx = np.arange(strata.size)
    out = idx.copy()
    for s in np.unique(strata):
        m = idx[strata == s]
        out[m] = rng.permutation(m)
    return out


def freedman_lane(y: np.ndarray, group: np.ndarray, z: np.ndarray | None, strata: np.ndarray,
                  n_perm: int, rng: np.random.Generator) -> dict:  # fmt: skip
    """Observed (coef, se, t) per column and the permutation t's (n_perm, G)."""
    y2 = np.asarray(y, dtype=float).reshape(group.size, -1)
    full, red = design(group, z)
    ols = _OLS(full)
    coef, se, t = ols.t_stats(y2)
    fitted = red @ np.linalg.lstsq(red, y2, rcond=None)[0]
    resid = y2 - fitted
    t_perm = np.empty((n_perm, y2.shape[1]))
    for b in range(n_perm):
        t_perm[b] = ols.t_stats(fitted + resid[permute_within(strata, rng)])[2]
    return {"coef": coef, "se": se, "t": t, "t_perm": t_perm}


def trend_test(readout: np.ndarray, group: np.ndarray, z: np.ndarray | None, strata: np.ndarray,
               n_perm: int, n_boot: int, rng: np.random.Generator) -> dict:  # fmt: skip
    """The primary test for a scalar readout."""
    r = np.asarray(readout, dtype=float)
    res = freedman_lane(r, group, z, strata, n_perm, rng)
    t, tp = float(res["t"][0]), res["t_perm"][:, 0]
    sd = float(r.std(ddof=1)) if r.size > 1 else float("nan")
    est = float(res["coef"][0]) / sd if sd > 0 else float("nan")
    boot = np.full(n_boot, np.nan)
    full_groups = [np.flatnonzero(group == g) for g in np.unique(group)]
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(m, m.size) for m in full_groups])
        rb = r[idx]
        sdb = rb.std(ddof=1)
        if sdb > 0:
            boot[b] = _t_stats(design(group[idx], None if z is None else np.asarray(z)[idx])[0],
                               rb.reshape(-1, 1))[0][0] / sdb  # fmt: skip
    ok = boot[np.isfinite(boot)]
    ci: list[float | None] = (
        [float(np.quantile(ok, 0.025)), float(np.quantile(ok, 0.975))] if ok.size else [None, None]
    )
    return {
        "estimate": est,
        "ci": ci,
        "t": t,
        "p": float((1 + np.sum(np.abs(tp) >= abs(t) - 1e-12)) / (1 + tp.size)),
        "n": int(r.size),
        "n_permutations": int(tp.size),
    }


def group_summary(values: np.ndarray, group: np.ndarray, names: tuple[str, ...]) -> dict:
    """n, 5/25/50/75/95th percentiles, mean and SE per group (aggregates only)."""
    out = {}
    for g, name in enumerate(names):
        v = np.asarray(values, dtype=float)[group == g]
        if v.size == 0:
            continue
        q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
        out[name] = {"n": int(v.size), **dict(zip(("q05", "q25", "q50", "q75", "q95"), q.tolist())),
                     "mean": float(v.mean()),
                     "se": float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else None}  # fmt: skip
    return out


def curve_test(curves: np.ndarray, group: np.ndarray, z: np.ndarray | None, strata: np.ndarray,
               names: tuple[str, ...], n_perm: int, n_boot: int, alpha: float,
               rng: np.random.Generator) -> dict:  # fmt: skip
    """Group mean curves with bootstrap bands, and the trend per grid point with the max-t
    family-wise test and simultaneous band."""
    c = np.asarray(curves, dtype=float)
    res = freedman_lane(c, group, z, strata, n_perm, rng)
    max_t = np.abs(res["t_perm"]).max(axis=1)
    thr = float(np.quantile(max_t, 1 - alpha))
    t_obs = np.abs(res["t"])
    p_global = float((1 + np.sum(max_t >= t_obs.max() - 1e-12)) / (1 + max_t.size))
    groups = {}
    for g, name in enumerate(names):
        m = np.flatnonzero(group == g)
        if m.size == 0:
            continue
        mean = c[m].mean(axis=0)
        boots = np.array([c[rng.choice(m, m.size)].mean(axis=0) for _ in range(n_boot)])
        groups[name] = {"n": int(m.size), "mean": mean.tolist(),
                        "lo": np.quantile(boots, 0.025, axis=0).tolist(),
                        "hi": np.quantile(boots, 0.975, axis=0).tolist()}  # fmt: skip
    coef, se = res["coef"], res["se"]
    return {
        "groups": groups,
        "trend": {
            "label": "Trend per group step",
            "estimate": coef.tolist(),
            "lo": (coef - thr * se).tolist(),
            "hi": (coef + thr * se).tolist(),
            "significant": (t_obs > thr).tolist(),
        },
        "max_t_threshold": thr,
        "p_global": p_global,
        "n_permutations": int(max_t.size),
    }
