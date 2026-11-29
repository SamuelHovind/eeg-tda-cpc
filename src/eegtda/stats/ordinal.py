"""Proportional-odds (cumulative logit) model in numpy/scipy; a binary outcome is the two-category
case, i.e. logistic regression.

    P(Y <= j | x) = F(t_j - x'b),  F = logistic,  t_0 < t_1 < ... (K - 1 thresholds)

Positive b means higher odds of a worse (higher) group. Thresholds are parameterised as
t_0 = a_0, t_j = t_(j-1) + exp(a_j), so they stay ordered without constraints. Fitted by BFGS with
the analytic gradient; standard errors from a finite-difference Hessian of that gradient. Written
here (not statsmodels) because Stage 9 refits it hundreds of times (permutation LR,
cross-validation) and the secure side should not depend on a heavier package for it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize
from scipy.special import expit
from scipy.stats import chi2


@dataclass
class POFit:
    coef: np.ndarray  # (p,)
    thresholds: np.ndarray  # (K - 1,)
    se: np.ndarray  # (p,), NaN if the Hessian is singular
    ll: float
    n: int
    n_categories: int
    converged: bool
    names: list[str] = field(default_factory=list)

    @property
    def k(self) -> int:
        return int(self.coef.size)


def _thresholds(a: np.ndarray) -> np.ndarray:
    return a[0] + np.concatenate([[0.0], np.cumsum(np.exp(a[1:]))])


def _nll_grad(theta: np.ndarray, x: np.ndarray, y: np.ndarray, k: int) -> tuple[float, np.ndarray]:
    p = x.shape[1]
    beta, a = theta[:p], theta[p:]
    t = _thresholds(a)
    eta = x @ beta
    upper = np.where(y < k - 1, t[np.minimum(y, k - 2)], np.inf)  # t_y
    lower = np.where(y > 0, t[np.maximum(y - 1, 0)], -np.inf)  # t_(y-1)
    fu, fl = expit(upper - eta), expit(lower - eta)
    prob = np.maximum(fu - fl, 1e-300)
    du, dl = fu * (1 - fu), fl * (1 - fl)  # densities at the two cut points (0 at +-inf)
    ll = float(np.log(prob).sum())
    d_eta = -(du - dl) / prob  # d log p / d eta
    g_beta = x.T @ d_eta
    g_t = np.zeros(k - 1)  # d ll / d t_j
    np.add.at(g_t, np.minimum(y, k - 2)[y < k - 1], (du / prob)[y < k - 1])
    np.add.at(g_t, np.maximum(y - 1, 0)[y > 0], (-dl / prob)[y > 0])
    g_a = np.empty(k - 1)
    g_a[0] = g_t.sum()
    tail = np.cumsum(g_t[::-1])[::-1]  # sum over j >= i
    g_a[1:] = np.exp(a[1:]) * tail[1:]
    return -ll, -np.concatenate([g_beta, g_a])


def fit_po(y: np.ndarray, x: np.ndarray | None = None, names: list[str] | None = None,
           with_se: bool = True) -> POFit:  # fmt: skip
    """Fit the model; y = 0..K-1 (every category present), x (n, p) or None (thresholds only)."""
    y = np.asarray(y, dtype=int)
    n = y.size
    x = np.zeros((n, 0)) if x is None else np.asarray(x, dtype=float).reshape(n, -1)
    k = int(y.max()) + 1
    if k < 2 or np.bincount(y, minlength=k).min() == 0:
        raise ValueError("every outcome category 0..K-1 must occur, with at least two categories")
    if not np.isfinite(x).all():
        raise ValueError("the design has missing or infinite values")
    p = x.shape[1]
    cum = np.cumsum(np.bincount(y, minlength=k))[:-1] / n
    t0 = np.log(cum / (1 - cum))
    a0 = np.concatenate([[t0[0]], np.log(np.maximum(np.diff(t0), 1e-6))])
    theta0 = np.concatenate([np.zeros(p), a0])
    res = optimize.minimize(_nll_grad, theta0, args=(x, y, k), jac=True, method="BFGS",
                            options={"maxiter": 1000, "gtol": 1e-7})  # fmt: skip
    theta = res.x
    se = np.full(p, np.nan)
    if with_se and p:
        h = _hessian(theta, x, y, k)
        try:
            cov = np.linalg.inv(h)
            d = np.diag(cov)[:p]
            se = np.where(d > 0, np.sqrt(np.abs(d)), np.nan)
        except np.linalg.LinAlgError:
            pass
    converged = bool(res.success) or bool(np.max(np.abs(res.jac)) < 1e-4)
    return POFit(coef=theta[:p], thresholds=_thresholds(theta[p:]), se=se, ll=-float(res.fun),
                 n=n, n_categories=k, converged=converged, names=list(names or []))  # fmt: skip


def _hessian(theta: np.ndarray, x: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    m = theta.size
    h = np.empty((m, m))
    eps = 1e-5
    for i in range(m):
        e = np.zeros(m)
        e[i] = eps
        h[:, i] = (_nll_grad(theta + e, x, y, k)[1] - _nll_grad(theta - e, x, y, k)[1]) / (2 * eps)
    return (h + h.T) / 2


def predict_proba(fit: POFit, x: np.ndarray | None) -> np.ndarray:
    """(n, K) category probabilities."""
    n = 0 if x is None else np.asarray(x).shape[0]
    eta = np.zeros(n) if x is None or fit.k == 0 else np.asarray(x, dtype=float) @ fit.coef
    cum = expit(fit.thresholds[None, :] - eta[:, None])
    cum = np.concatenate([np.zeros((cum.shape[0], 1)), cum, np.ones((cum.shape[0], 1))], axis=1)
    return np.diff(cum, axis=1)


def risk_at_least(fit: POFit, x: np.ndarray | None, category: int = 1) -> np.ndarray:
    """P(Y >= category): with groups CPC 1-2 / 3 / 4-5 and category 1, the risk of CPC 3-5."""
    eta = np.zeros(np.asarray(x).shape[0]) if fit.k == 0 else np.asarray(x, dtype=float) @ fit.coef
    return 1.0 - expit(fit.thresholds[category - 1] - eta)


def lr_test(full: POFit, reduced: POFit) -> dict:
    """Likelihood-ratio test of nested fits on the same patients."""
    if full.n != reduced.n:
        raise ValueError("the models were fitted to different patients")
    df = full.k - reduced.k
    stat = 2.0 * (full.ll - reduced.ll)
    ok = bool(np.isfinite(stat) and stat > -1e-6 and full.converged and reduced.converged)
    return {"lr": float(max(stat, 0.0)), "df": int(df), "p": float(chi2.sf(max(stat, 0.0), df)),
            "ok": ok}  # fmt: skip
