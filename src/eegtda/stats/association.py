"""Trend over the ordered CPC groups, permutation within strata, and the correction for several measures."""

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


def permute_within(strata: np.ndarray, rng: np.random.Generator, keys: np.ndarray | None = None) -> np.ndarray:
    """An index permutation that only moves patients within their stratum. keys: one random number per
    patient that fixes the order; the same keys give the same permutation for another measure."""
    idx = np.arange(strata.size)
    out = idx.copy()
    for s in np.unique(strata):
        m = idx[strata == s]
        out[m] = rng.permutation(m) if keys is None else m[np.argsort(keys[m])]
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


def max_lr(tests: dict[str, tuple[float, np.ndarray | None]]) -> dict[str, float]:
    """Westfall-Young step-down p-values. tests: name -> (likelihood ratio, the ratios of the permutations,
    None if the model could not be fitted). Permutation b must be the same for all. The largest ratio is
    compared with the largest of all measures in each permutation, the next with the largest of the rest,
    and so on; a p-value is never below the one before it. Measures that say almost the same are hardly
    corrected, where Holm would count each as a new test."""
    order = sorted((k for k, (_, null) in tests.items() if null is not None), key=lambda k: -tests[k][0])
    out, running = {k: 1.0 for k in tests}, 0.0
    for i, k in enumerate(order):
        top = np.max([tests[j][1] for j in order[i:]], axis=0)
        running = max(running, float((1 + np.sum(top >= tests[k][0] - 1e-9)) / (1 + top.size)))
        out[k] = running
    return out
