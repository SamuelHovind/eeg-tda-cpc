"""Out-of-fold prediction of one measure from others: how much of a topological measure is ordinary EEG?"""

from __future__ import annotations

import numpy as np

LAMBDAS = np.logspace(-3, 3, 13)


def _ridge_loo_lambda(x: np.ndarray, y: np.ndarray) -> float:
    """Penalty with the smallest closed-form leave-one-out error (x standardised, y centred)."""
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    best, best_err = LAMBDAS[0], np.inf
    uty = u.T @ y
    for lam in LAMBDAS:
        d = s**2 / (s**2 + lam)
        fit = u @ (d * uty)
        # 1 / n: the mean was fitted too. Without it a penalty near 0 looked perfect when there were
        # about as many features as patients
        h = (u**2 * d).sum(axis=1) + 1.0 / len(y)
        err = np.mean(((y - fit) / np.clip(1 - h, 1e-6, None)) ** 2)
        if err < best_err:
            best, best_err = lam, err
    return float(best)


def cv_r2(y: np.ndarray, x: np.ndarray, folds: int = 10, seed: int = 0) -> float:
    """Out-of-fold R^2 of a ridge fit (features standardised on each training fold)."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    ok = np.isfinite(y) & np.isfinite(x).all(axis=1)
    y, x = y[ok], x[ok]
    n = y.size
    if n < 2 * folds or x.shape[1] == 0 or y.std() == 0:
        return float("nan")
    idx = np.random.default_rng(seed).permutation(n)
    pred = np.empty(n)
    for k in range(folds):
        te = idx[k::folds]
        tr = np.setdiff1d(idx, te)
        mu, sd = x[tr].mean(axis=0), x[tr].std(axis=0)
        keep = sd > 1e-9 * (1.0 + np.abs(mu))  # a constant column has a tiny SD from rounding
        if not keep.any():
            pred[te] = y[tr].mean()
            continue
        xt = (x[tr][:, keep] - mu[keep]) / sd[keep]
        xe = (x[te][:, keep] - mu[keep]) / sd[keep]
        ym = y[tr].mean()
        lam = _ridge_loo_lambda(xt, y[tr] - ym)
        beta = np.linalg.solve(xt.T @ xt + lam * np.eye(xt.shape[1]), xt.T @ (y[tr] - ym))
        pred[te] = ym + xe @ beta
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
