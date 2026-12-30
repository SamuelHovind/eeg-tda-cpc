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
                n_perm: int, n_boot: int, n_splits: int, n_repeats: int, keys: np.ndarray | None = None) -> dict[str, Any]:  # fmt: skip
    """y = 0, 1(, 2); base: covariates and ordinary measures; n_perm = 0: no permutation, no p-value.
    keys (n_perm, patients): permutations shared with other measures; then `lr` and `lr_permuted` are returned too."""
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
        if keys is not None:
            out.update(lr=float(lr["lr"]), lr_permuted=None)
        if ok:
            _, red = design(np.zeros(y.size), base)
            fitted = red @ np.linalg.lstsq(red, x, rcond=None)[0]
            resid = x - fitted
            null = [2 * (fit_po(y, np.hstack([base, fitted + resid[permute_within(strata, rng, None if keys is None else keys[i])]]), with_se=False).ll - m0.ll)
                    for i in range(n_perm)]  # fmt: skip
            if keys is not None:
                out["lr_permuted"] = np.array(null)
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
                    measure_halves: np.ndarray) -> float:  # fmt: skip
    """p of the measure in a linear model of the outcome group in which the noise of the ordinary measures
    is taken out. They enter as ONE number, their best straight-line prediction of the measure: that is
    all that can give it credit wrongly, and one number can be corrected with few patients. Its noise is
    estimated from the difference between the two halves of the recording and subtracted (errors in
    variables, robust standard error). So is the noise it shares with the measure, which comes from the
    same minutes: taking out one without the other gives the measure credit for shared noise. Noise that
    both halves share is not seen. If the correction leaves nothing to fit, p = 1.
    whole (n, F), halves (2, n, F), measure (n,), measure_halves (2, n); each pair of halves is put on the
    scale on which its mean varies as much as the whole. z: covariates without noise."""
    from sklearn.linear_model import RidgeCV

    def on_scale(h: np.ndarray, whole: np.ndarray) -> np.ndarray:
        sd = h.mean(axis=0).std(axis=0)
        return h * np.where(sd > 1e-12, whole.std(axis=0) / np.maximum(sd, 1e-12), 1.0)

    n = len(y)
    halves, mh = on_scale(np.asarray(halves), whole), on_scale(np.asarray(measure_halves), measure)
    e = (mh[0] - mh[1]) / 2
    e = (e - e.mean()) / max(measure.std(), 1e-12)
    w = RidgeCV(np.logspace(-2, 4, 13)).fit(whole, measure).coef_
    s, d = whole @ w, (halves[0] - halves[1]) @ w / 2
    if s.std() < 1e-9:  # the ordinary measures say nothing about this one
        s, d = np.zeros(n), np.zeros(n)
    else:
        s, d = (s - s.mean()) / s.std(), (d - d.mean()) / s.std()
        d *= np.sqrt(min(d.var(), 0.8) / max(d.var(), 1e-12))  # never more than 80 % noise
    a = np.column_stack([s, _standardise(z)[0], _standardise(measure[:, None])[0]]) if z.shape[1] else np.column_stack(
        [s, _standardise(measure[:, None])[0]])  # fmt: skip
    t = y - y.mean()
    c = a.T @ a / n
    shared = float((d * e).mean())
    c[0, 0] -= d.var()
    c[0, -1] -= shared
    c[-1, 0] -= shared
    if s.std() > 0 and np.linalg.eigvalsh(c)[0] < 1e-3:
        return 1.0
    inv = np.linalg.pinv(c)
    beta = inv @ (a.T @ t / n)
    psi = a * (t - a @ beta)[:, None]
    psi[:, 0] += d**2 * beta[0] + d * e * beta[-1]
    psi[:, -1] += d * e * beta[0]
    var = inv[-1] @ (psi.T @ psi / n) @ inv[-1] / max(n - a.shape[1] - 1, 1)
    return float(2 * norm.sf(abs(beta[-1]) / np.sqrt(var))) if var > 0 else float("nan")
