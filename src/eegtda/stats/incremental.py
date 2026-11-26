"""Incremental value: does topology add to the classical benchmarks? (reported on confirmation data)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from eegtda.stats.models import FitResult, fit_outcome_model, lr_test
from eegtda.utils.compat import zip_strict


def _zscore(df: pd.DataFrame) -> pd.DataFrame:
    sd = df.std(ddof=1).replace(0.0, np.nan)
    return ((df - df.mean()) / sd).dropna(axis=1, how="all")


def _partial_r2(full: FitResult, reduced: FitResult) -> float:
    """McFadden pseudo-R^2 of the full model relative to the reduced one: 1 - LL_full / LL_reduced."""
    return float(1.0 - full.ll / reduced.ll)


def incremental_value(
    benchmarks: pd.DataFrame,
    topology_pcs: pd.DataFrame,
    outcome: np.ndarray,
    covariates: pd.DataFrame,
    ordinal: bool,
    n_bootstrap: int,
    alpha: float,
    rng: np.random.Generator,
    n_jobs: int = 1,
    quadratic: bool = True,
) -> dict[str, Any]:
    """Benchmarks-only model vs benchmarks + landscape PCs (patient-level).

    Reduced model: covariates + benchmarks (+ their squares, ``quadratic=True``). Full model: reduced + the frozen landscape PCs. Reports
    the likelihood-ratio test, the change in log-likelihood and the partial pseudo-R^2, with a
    patient-level bootstrap CI (refits both models on each resample; ``n_bootstrap=0`` skips it).
    Benchmarks: background fractions, suppression, band power, mean dwPLI, spread, effective
    dimension, NN distance, raw H0, reliability index. Raw (unscaled) benchmarks are z-scored.
    """
    n = len(outcome)
    for name, df in (("benchmarks", benchmarks), ("topology_pcs", topology_pcs), ("covariates", covariates)):
        if len(df) != n:
            raise ValueError(f"{name} and outcome differ in length")
    y = np.asarray(outcome)
    zb = _zscore(benchmarks.reset_index(drop=True))
    parts = [covariates.reset_index(drop=True), zb]
    if quadratic:  # topology depends on spread/dimension non-linearly: give the benchmarks that freedom
        parts.append((zb**2).add_suffix("_sq"))
    base = pd.concat(parts, axis=1)
    pcs = _zscore(topology_pcs.reset_index(drop=True))
    full_x = pd.concat([base, pcs], axis=1)

    reduced = fit_outcome_model(y, base, ordinal)
    full = fit_outcome_model(y, full_x, ordinal)
    out: dict[str, Any] = {
        "n": int(n),
        "n_benchmark_columns": int(base.shape[1]),
        "n_topology_components": int(pcs.shape[1]),
        "converged": bool(full.converged and reduced.converged),
    }
    if not out["converged"]:
        return out
    out["lr_test"] = lr_test(full, reduced)
    if not out["lr_test"]["ok"]:
        out["converged"] = False
        out["reason"] = "full model fits worse than the nested model: optimisation failure or separation"
        del out["lr_test"]
        return out
    out["partial_pseudo_r2"] = _partial_r2(full, reduced)
    out["mcfadden_r2_reduced"] = reduced.mcfadden_r2
    out["mcfadden_r2_full"] = full.mcfadden_r2

    if n_bootstrap > 0:
        seeds = rng.integers(0, 2**31 - 1, n_bootstrap)

        def one(seed: int) -> tuple[float, float] | None:
            r = np.random.default_rng(int(seed))
            idx = r.integers(0, n, n)
            yb = y[idx]
            if np.unique(yb).size < 2:
                return None
            rb = fit_outcome_model(yb, base.iloc[idx], ordinal)
            fb = fit_outcome_model(yb, full_x.iloc[idx], ordinal)
            if rb.converged and fb.converged and fb.ll >= rb.ll - 1e-6:
                return fb.ll - rb.ll, _partial_r2(fb, rb)
            return None

        done = [d for d in Parallel(n_jobs=n_jobs)(delayed(one)(sd) for sd in seeds) if d is not None]
        if len(done) >= max(10, n_bootstrap // 2):
            deltas, r2s = zip_strict(*done)
            q = [alpha / 2, 1 - alpha / 2]
            out["bootstrap"] = {
                "n_ok": len(done),
                "delta_ll_ci": [float(v) for v in np.quantile(deltas, q)],
                "partial_pseudo_r2_ci": [float(v) for v in np.quantile(r2s, q)],
            }
    return out
