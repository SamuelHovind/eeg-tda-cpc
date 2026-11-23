"""Secondary (temporal) endpoint vs outcome.

The temporal endpoint is recurrence quantification of the window sequence, NOT topology. It is
compared with the plain autocorrelation of the same sequence (the comparator) and adjusted for the
classical benchmarks, so a recurrence effect that is just autocorrelation or spread is not credited
as new temporal organization.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from eegtda.stats.models import fit_outcome_model, lr_test

SCALARS = ("recurrence_scalar", "leave_and_return")  # locked summary; leave-and-return is secondary
COMPARATOR = "autocorr_scalar"


def temporal_endpoint_test(
    temporal: pd.DataFrame,
    outcome: np.ndarray,
    benchmarks: pd.DataFrame,
    covariates: pd.DataFrame,
    ordinal: bool,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Locked recurrence scalar vs outcome, adjusted for autocorrelation (the comparator) and
    benchmarks; the leave-and-return variant is reported as secondary.

    Per scalar: the likelihood-ratio test of ``outcome ~ covariates + benchmarks + autocorrelation
    (+ scalar)`` and the scalar's coefficient per SD with a Wald CI. Patients without a value are
    dropped and counted.
    """
    from scipy import stats as sps

    y = np.asarray(outcome)
    out: dict[str, Any] = {}
    for name in SCALARS:
        if name not in temporal.columns or COMPARATOR not in temporal.columns:
            out[name] = {"available": False, "reason": f"column {name!r} or {COMPARATOR!r} missing"}
            continue
        t = temporal.reset_index(drop=True)
        ok = t[[name, COMPARATOR]].notna().all(axis=1).to_numpy()
        b = benchmarks.reset_index(drop=True)[ok]
        sd = b.std(ddof=1).replace(0.0, np.nan)
        zb = ((b - b.mean()) / sd).dropna(axis=1, how="all")

        def z(v: pd.Series) -> pd.Series:
            return (v - v.mean()) / v.std(ddof=1)

        base = pd.concat(
            [covariates.reset_index(drop=True)[ok].reset_index(drop=True), zb.reset_index(drop=True),
             z(t.loc[ok, COMPARATOR]).reset_index(drop=True).rename("autocorrelation")],
            axis=1,
        )  # fmt: skip
        full_x = base.assign(**{name: z(t.loc[ok, name]).reset_index(drop=True)})
        reduced = fit_outcome_model(y[ok], base, ordinal)
        full = fit_outcome_model(y[ok], full_x, ordinal)
        entry: dict[str, Any] = {
            "available": True,
            "n": int(ok.sum()),
            "n_missing": int((~ok).sum()),
            "converged": bool(full.converged and reduced.converged),
        }
        if entry["converged"]:
            lr = lr_test(full, reduced)
            if lr["ok"]:
                k = full.names.index(name)
                zc = sps.norm.ppf(1 - alpha / 2)
                entry["lr_test"] = lr
                entry["coef_per_sd"] = float(full.coef[k])
                entry["ci"] = [float(full.coef[k] - zc * full.se[k]), float(full.coef[k] + zc * full.se[k])]
            else:
                entry["converged"] = False
        out[name] = entry
    return out
