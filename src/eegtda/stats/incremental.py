"""Does a topological measure add to the ordinary measures? Two proportional-odds models of the CPC
group: the ordinary ones, and the same plus the measure.

  p            likelihood ratio of the two, against the same with the measure's residual permuted within
               strata (Freedman-Lane)
  odds ratio   per SD of the measure, with a Wald interval
  AUROC        for CPC 3-5 against 1-2 in patients not used to fit (repeated cross-validation), its gain
               with a patient-bootstrap interval
  noise_corrected   the same question when the ordinary measures are allowed to be noisy
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import norm

from eegtda.stats.association import design, permute_within
from eegtda.stats.ordinal import fit_po, lr_test, risk_at_least


def components(c: np.ndarray, share: float) -> np.ndarray:
    """Principal components of the standardised columns that hold `share` of their variance."""
    c = _standardise(c)[0]
    u, s, _ = np.linalg.svd(c, full_matrices=False)
    k = int(np.searchsorted(np.cumsum(s**2) / np.sum(s**2), share) + 1)
    return u[:, :k] * s[:k]


def _standardise(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    mu, sd = train.mean(axis=0), train.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return [(a - mu) / sd for a in (train, *others)]


def auroc(y: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney AUROC (ties count one half)."""
    from scipy.stats import rankdata

    y = np.asarray(y).astype(bool)
    n = int(y.sum())
    if n in (0, y.size):
        return float("nan")
    return float((rankdata(score)[y].sum() - n * (n + 1) / 2) / (n * (y.size - n)))


def interval(v: np.ndarray) -> list[float]:
    return [float(x) for x in np.quantile(v, [0.025, 0.975])]


def resample(bad: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Patients drawn with replacement within the two outcome groups."""
    return np.concatenate([rng.choice(g, g.size) for g in (np.flatnonzero(bad), np.flatnonzero(~bad))])


def folds(y: np.ndarray, k: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Test parts of a stratified split."""
    fold = np.empty(y.size, dtype=int)
    for c in np.unique(y):
        m = rng.permutation(np.flatnonzero(y == c))
        fold[m] = np.arange(m.size) % k
    return [np.flatnonzero(fold == f) for f in range(k)]


def out_of_fold_risk(y: np.ndarray, x: np.ndarray, splits: list[list[np.ndarray]]) -> np.ndarray:
    """Mean risk of CPC 3-5 over the repeats, each patient predicted by models not fitted on them."""
    p = np.zeros(y.size)
    for parts in splits:
        for te in parts:
            tr = np.setdiff1d(np.arange(y.size), te)
            a, b = _standardise(x[tr], x[te])
            keep = a.std(axis=0) > 1e-9
            p[te] += risk_at_least(fit_po(y[tr], a[:, keep], with_se=False), b[:, keep], 1) / len(splits)
    return p


def added_value(y: np.ndarray, base: np.ndarray, measure: np.ndarray, strata: np.ndarray, rng: np.random.Generator,
                n_perm: int, n_boot: int, n_splits: int, n_repeats: int) -> dict[str, Any]:  # fmt: skip
    """y = 0, 1(, 2); base: covariates and ordinary measures; n_perm = 0: no permutation, no p-value."""
    base = _standardise(base[:, base.std(axis=0) > 1e-12])[0]
    x = _standardise(np.asarray(measure, dtype=float).reshape(-1, 1))[0]
    m0, m1 = fit_po(y, base, with_se=False), fit_po(y, np.hstack([base, x]))
    lr = lr_test(m1, m0)
    b, se = float(m1.coef[-1]), float(m1.se[-1])
    ok = bool(lr["ok"] and se < 5)  # larger: the groups are fully separated, no estimate exists
    out: dict[str, Any] = {"fit_ok": ok, "odds_ratio_per_sd": float(np.exp(b)) if ok else None,
                           "odds_ratio_ci": [float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))] if ok else None}  # fmt: skip
    if n_perm:
        out["p"] = 1.0  # a model that cannot be fitted shows nothing
        if ok:
            _, red = design(np.zeros(y.size), base)
            fitted = red @ np.linalg.lstsq(red, x, rcond=None)[0]
            resid = x - fitted
            null = [2 * (fit_po(y, np.hstack([base, fitted + resid[permute_within(strata, rng)]]), with_se=False).ll - m0.ll)
                    for _ in range(n_perm)]  # fmt: skip
            out["p"] = float((1 + np.sum(np.array(null) >= lr["lr"] - 1e-9)) / (1 + n_perm))
    splits = [folds(y, n_splits, rng) for _ in range(n_repeats)]
    bad = y >= 1
    r0, r1 = out_of_fold_risk(y, base, splits), out_of_fold_risk(y, np.hstack([base, x]), splits)
    boot = np.array([[auroc(bad[i], r[i]) for r in (r0, r1)] for i in (resample(bad, rng) for _ in range(n_boot))])
    a0, a1 = auroc(bad, r0), auroc(bad, r1)
    out.update(auroc_ordinary=a0, auroc_ordinary_ci=interval(boot[:, 0]), auroc_with_measure=a1,
               auroc_gain={"estimate": a1 - a0, "ci": interval(boot[:, 1] - boot[:, 0])})  # fmt: skip
    return out


def noise_corrected(y: np.ndarray, z: np.ndarray, whole: np.ndarray, halves: np.ndarray, measure: np.ndarray,
                    share: float) -> float:  # fmt: skip
    """p of the measure in a linear model of the outcome group in which the noise of the ordinary measures
    is taken out: its covariance is estimated from the difference between the two halves of the recording
    and subtracted (errors in variables, robust standard error). Noise that both halves share is not
    seen. whole (n, F) and halves (2, n, F) on the same scale; z: covariates without noise."""
    n = len(y)
    m, sd = whole.mean(axis=0), np.where(whole.std(axis=0) > 1e-12, whole.std(axis=0), 1.0)
    q = (whole - m) / sd
    w, v = np.linalg.eigh(q.T @ q / n)
    w, v = w[::-1], v[:, ::-1]
    k = int(np.searchsorted(np.cumsum(w) / w.sum(), share) + 1)
    load = v[:, :k] / np.sqrt(w[:k])
    d = ((halves[0] - halves[1]) / sd) @ load / 2
    d = d - d.mean(axis=0)
    a = np.hstack([q @ load, _standardise(np.column_stack([measure, z]))[0]])
    a = np.hstack([a[:, :k], a[:, k + 1 :], a[:, [k]]])  # components, covariates, measure
    a = a[:, a.std(axis=0) > 1e-9]
    t = y - y.mean()
    lam, u = np.linalg.eigh(d.T @ d / n)
    d = (d @ u) * np.sqrt(np.minimum(lam, 0.8) / np.maximum(lam, 1e-9)) @ u.T  # never more than 80 % noise
    s = a.T @ a / n
    s[:k, :k] -= d.T @ d / n
    inv = np.linalg.pinv(s)
    beta = inv @ (a.T @ t / n)
    psi = a * (t - a @ beta)[:, None]
    psi[:, :k] += d * (d @ beta[:k])[:, None]
    var = inv[-1] @ (psi.T @ psi / n) @ inv[-1] / max(n - a.shape[1] - 1, 1)
    return float(2 * norm.sf(abs(beta[-1]) / np.sqrt(var))) if var > 0 else float("nan")
