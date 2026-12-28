"""Trend over the ordered CPC groups, permutation within strata, and the Holm correction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def design(group: np.ndarray, z: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """(full, reduced) designs: [1, group, Z] and [1, Z]; constant Z columns dropped."""
    n = group.size
    z = np.zeros((n, 0)) if z is None else np.asarray(z, dtype=float).reshape(n, -1)
    z = z[:, z.std(axis=0) > 1e-12] if z.shape[1] else z
    one = np.ones((n, 1))
    return np.hstack([one, group.reshape(-1, 1).astype(float), z]), np.hstack([one, z])


def permute_within(strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """An index permutation that only moves patients within their stratum."""
    idx = np.arange(strata.size)
    out = idx.copy()
    for s in np.unique(strata):
        m = idx[strata == s]
        out[m] = rng.permutation(m)
    return out


def trend(x: np.ndarray, group: np.ndarray, z: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, list[float]]:
    """(change of x per group step in SD units with z in the model, 95 % interval from patients drawn
    again within their groups)."""
    def slope(i: np.ndarray) -> float:
        full, _ = design(group[i], z[i])
        sd = x[i].std(ddof=1)
        return float(np.linalg.lstsq(full, x[i], rcond=None)[0][1] / sd) if sd > 0 else float("nan")

    members = [np.flatnonzero(group == g) for g in np.unique(group)]
    boot = [slope(np.concatenate([rng.choice(m, m.size) for m in members])) for _ in range(n_boot)]
    return slope(np.arange(x.size)), [float(v) for v in np.nanquantile(boot, [0.025, 0.975])]


def make_strata(columns: pd.DataFrame, min_size: int) -> np.ndarray:
    """One label per patient from the joint levels of `columns`; strata with fewer than `min_size`
    patients are pooled, so permutations within strata stay informative."""
    if columns.shape[1] == 0:
        return np.zeros(len(columns), dtype=object)
    labels = columns.astype(str).agg("|".join, axis=1).to_numpy(dtype=object)
    counts = pd.Series(labels).value_counts()
    small = set(counts.index[counts < min_size])
    return np.array(["pooled" if lab in small else lab for lab in labels], dtype=object)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out
