"""Small outcome-model helpers shared by the primary, incremental and secondary analyses.

Ordinal outcomes (CPC 1-5) use a proportional-odds (ordered logit) model, binary outcomes a
logistic model. Positive coefficients mean higher odds of a WORSE outcome (higher CPC).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as sps


@dataclass
class FitResult:
    ll: float  # maximised log-likelihood
    null_ll: float  # intercept/threshold-only log-likelihood (same patients)
    n: int
    k: int  # number of slope coefficients
    names: list[str] = field(default_factory=list)
    coef: np.ndarray = field(default_factory=lambda: np.empty(0))
    se: np.ndarray = field(default_factory=lambda: np.empty(0))
    converged: bool = True

    @property
    def mcfadden_r2(self) -> float:
        return 1.0 - self.ll / self.null_ll if self.null_ll != 0 else float("nan")


def _null_ll(y: np.ndarray) -> float:
    _, counts = np.unique(y, return_counts=True)
    n = counts.sum()
    return float(np.sum(counts * np.log(counts / n)))


def _clean_design(x: pd.DataFrame | np.ndarray | None, n: int) -> pd.DataFrame:
    if x is None:
        return pd.DataFrame(index=range(n))
    df = pd.DataFrame(x).reset_index(drop=True)
    df.columns = [str(c) for c in df.columns]
    if len(df) != n:
        raise ValueError("Design matrix and outcome differ in length")
    if df.isna().any().any():
        raise ValueError("Design matrix contains missing values")
    keep = df.columns[df.std(ddof=0) > 1e-12]
    return df[keep].astype(float)


def fit_outcome_model(y: np.ndarray, x: pd.DataFrame | np.ndarray | None, ordinal: bool) -> FitResult:
    """Fit y ~ x. ``ordinal=True``: ordered logit on all categories present; else logistic (y in {0,1}).

    Constant columns are dropped. With no usable columns the null model is returned (analytic
    likelihood), so nested comparisons against a covariate-free model work.
    """
    y = np.asarray(y)
    n = y.shape[0]
    design = _clean_design(x, n)
    null_ll = _null_ll(y)
    if design.shape[1] == 0:
        return FitResult(ll=null_ll, null_ll=null_ll, n=n, k=0)
    import statsmodels.api as sm
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    converged = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if ordinal:
                cats = np.unique(y)
                yc = pd.Categorical(y, categories=cats, ordered=True)
                res = OrderedModel(yc, design, distr="logit").fit(method="bfgs", disp=False, maxiter=500)
                k = design.shape[1]
                coef, se = np.asarray(res.params)[:k], np.asarray(res.bse)[:k]
                converged = bool(res.mle_retvals.get("converged", True))
            else:
                res = sm.Logit(y.astype(float), sm.add_constant(design, has_constant="add")).fit(
                    disp=False, maxiter=200
                )
                coef, se = np.asarray(res.params)[1:], np.asarray(res.bse)[1:]
                converged = bool(res.mle_retvals.get("converged", True))
            ll = float(res.llf)
        except Exception:  # separation, singularity: report as non-converged rather than crash
            return FitResult(ll=float("nan"), null_ll=null_ll, n=n, k=design.shape[1],
                             names=list(design.columns), converged=False)
    return FitResult(ll=ll, null_ll=null_ll, n=n, k=design.shape[1], names=list(design.columns),
                     coef=coef, se=se, converged=converged)


def lr_test(full: FitResult, reduced: FitResult) -> dict[str, float]:
    """Likelihood-ratio test of nested models fitted to the same patients."""
    if full.n != reduced.n:
        raise ValueError("Models were fitted to different patients")
    df = full.k - reduced.k
    if df <= 0:
        raise ValueError("Full model must have more parameters than the reduced model")
    stat = 2.0 * (full.ll - reduced.ll)
    # a nested model can never fit worse; a drop means the optimiser failed (e.g. separation)
    ok = bool(np.isfinite(stat) and stat > -1e-6)
    return {
        "ok": ok,
        "delta_ll": float(full.ll - reduced.ll),
        "lr": float(stat),
        "df": int(df),
        "p": float(sps.chi2.sf(max(stat, 0.0), df)),
        "delta_mcfadden_r2": float(full.mcfadden_r2 - reduced.mcfadden_r2),
    }


def coefficient_table(fit: FitResult, alpha: float = 0.05) -> pd.DataFrame:
    z = sps.norm.ppf(1 - alpha / 2)
    z_stat = fit.coef / fit.se
    return pd.DataFrame(
        {
            "coef": fit.coef,
            "se": fit.se,
            "lo": fit.coef - z * fit.se,
            "hi": fit.coef + z * fit.se,
            "p": 2 * sps.norm.sf(np.abs(z_stat)),
        },
        index=fit.names,
    )
