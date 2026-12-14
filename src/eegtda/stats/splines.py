"""Restricted (natural) cubic spline basis, Harrell's parameterisation (Regression Modeling
Strategies, 2nd ed., section 2.4.5): linear beyond the outer knots, k knots -> k - 1 columns
(x itself plus k - 2 non-linear terms). Knots at Harrell's default quantiles of the data.
Used for the Stage 9 signal-quality adjusters (stats.snr_adjusters)."""

from __future__ import annotations

import numpy as np

HARRELL_QUANTILES = {
    3: (0.10, 0.50, 0.90),
    4: (0.05, 0.35, 0.65, 0.95),
    5: (0.05, 0.275, 0.50, 0.725, 0.95),
}


def rcs_knots(x: np.ndarray, n_knots: int) -> np.ndarray:
    """Knots at Harrell's quantiles of the finite values; fewer if they are not distinct."""
    if n_knots not in HARRELL_QUANTILES:
        raise ValueError(f"spline_knots must be one of {sorted(HARRELL_QUANTILES)}")
    v = np.asarray(x, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.zeros(0)
    return np.unique(np.quantile(v, HARRELL_QUANTILES[n_knots]))


def rcs_basis(x: np.ndarray, knots: np.ndarray, include_linear: bool = True) -> np.ndarray:
    """(n, k - 1) basis (or (n, k - 2) without the linear term); with fewer than 3 distinct knots
    only the linear term (or nothing)."""
    x = np.asarray(x, dtype=float)
    t = np.asarray(knots, dtype=float)
    cols = [x] if include_linear else []
    k = t.size
    if k >= 3:
        scale = (t[-1] - t[0]) ** 2

        def p3(u: np.ndarray) -> np.ndarray:
            return np.where(u > 0, u, 0.0) ** 3

        for j in range(k - 2):
            cols.append((p3(x - t[j])
                         - p3(x - t[-2]) * (t[-1] - t[j]) / (t[-1] - t[-2])
                         + p3(x - t[-1]) * (t[-2] - t[j]) / (t[-1] - t[-2])) / scale)  # fmt: skip
    return np.column_stack(cols) if cols else np.zeros((x.size, 0))
