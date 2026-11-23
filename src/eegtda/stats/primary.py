"""Primary (shape) analysis: ONE joint test on scale-normalized H0 + H1 persistence landscapes.

Weighting of H0 vs H1 is fixed in discovery (decision `h0_h1_weighting`, together with the block
scales in `frozen.FrozenFeatures`). H0 and H1 are also reported separately; raw diagrams / Betti
curves are descriptive. The specifically topological claim of the project rests on this test (the
temporal endpoint is recurrence quantification).

The statistic is distance-based (PERMANOVA family, Euclidean on the weighted landscape vector):

* ``trend``  -- squared norm of the covariance between landscape and the outcome score, divided by
  the outcome variance. For a binary outcome this is exactly the between-group sum of squares; for
  the ordinal CPC 1-5 it is the linear trend across categories.
* ``anova``  -- between-category sum of squares treating all CPC categories as unordered
  (supplementary; shows whether differences are non-monotone).

Both are reported as an R^2: the share of total landscape variance explained. Permutations shuffle
the outcome within strata (sex / hardware layout); covariates beyond the strata are handled in the
ordinal model below, not here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from eegtda.stats.curves import permutation_chunks
from eegtda.stats.frozen import Projector, combine_blocks
from eegtda.stats.models import coefficient_table, fit_outcome_model, lr_test


def _views(
    blocks: dict[str, np.ndarray], scales: dict[str, float], weights: dict[str, float]
) -> dict[str, np.ndarray]:
    """Centered feature matrices for the joint test and each homology dimension on its own."""
    out = {"joint": combine_blocks(blocks, scales, weights)}
    for name in blocks:
        out[name] = combine_blocks({name: blocks[name]}, scales, weights)
    return {k: v - v.mean(axis=0) for k, v in out.items()}


def joint_landscape_test(
    blocks: dict[str, np.ndarray],
    outcome: np.ndarray,
    strata: np.ndarray | None,
    n_permutations: int,
    rng: np.random.Generator,
    scales: dict[str, float],
    weights: dict[str, float],
) -> dict[str, Any]:
    """Permutation test of landscape ~ outcome. Returns, for ``joint`` (the primary), ``h0`` and ``h1``:
    ``r2_trend`` / ``p_trend`` and ``r2_anova`` / ``p_anova``.

    `outcome` is the analysis outcome (ordinal 1-5 or binary 0/1), already without missing values.
    """
    y = np.asarray(outcome, dtype=float)
    n = y.shape[0]
    if n < 10 or np.ptp(y) == 0:
        raise ValueError("Need >= 10 patients and an outcome with variation")
    views = _views(blocks, scales, weights)
    ss_total = {k: float(np.sum(v**2)) for k, v in views.items()}
    yc = y - y.mean()
    yy = float(yc @ yc)
    cats = np.unique(y)

    def trend(x: np.ndarray, yp: np.ndarray) -> np.ndarray:
        yp = np.atleast_2d(yp)
        return np.sum(((yp - y.mean()) @ x) ** 2, axis=1) / yy

    def anova(x: np.ndarray, yp: np.ndarray) -> np.ndarray:
        yp = np.atleast_2d(yp)
        ss = np.zeros(yp.shape[0])
        for c in cats:
            ind = (yp == c).astype(float)
            ss += np.sum((ind @ x) ** 2, axis=1) / np.maximum(ind.sum(axis=1), 1)
        return ss

    stats_fns = (("trend", trend), ("anova", anova))
    obs = {(v, s): float(fn(views[v], y)[0]) for v in views for s, fn in stats_fns}
    ge = dict.fromkeys(obs, 0)
    tol = {k: 1e-12 * max(1.0, abs(val)) for k, val in obs.items()}
    perm_strata = None if strata is None else np.asarray(strata)
    for yp in permutation_chunks(y, perm_strata, n_permutations, rng):
        for v in views:
            for s, fn in stats_fns:
                ge[(v, s)] += int(np.sum(fn(views[v], yp) >= obs[(v, s)] - tol[(v, s)]))
    out: dict[str, Any] = {"n": int(n), "n_permutations": int(n_permutations), "categories": [float(c) for c in cats]}
    for v in views:
        out[v] = {
            "r2_trend": obs[(v, "trend")] / ss_total[v],
            "p_trend": (1 + ge[(v, "trend")]) / (n_permutations + 1),
            "r2_anova": obs[(v, "anova")] / ss_total[v],
            "p_anova": (1 + ge[(v, "anova")]) / (n_permutations + 1),
        }
    return out


def ordinal_landscape_model(
    blocks: dict[str, np.ndarray],
    outcome: np.ndarray,
    covariates: pd.DataFrame,
    projector: Projector,
    scales: dict[str, float],
    weights: dict[str, float],
    ordinal: bool,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Alternative primary: (ordered) logistic model on a FIXED number of landscape principal
    components (the frozen discovery projector). Reports each PC's coefficient (per SD of the PC,
    discovery SD) and the joint likelihood-ratio test of the PCs against the covariate-only model.
    """
    x = combine_blocks(blocks, scales, weights)
    pcs = projector.transform(x) / np.sqrt(projector.explained_variance)
    pc_df = pd.DataFrame(pcs, columns=[f"PC{i + 1}" for i in range(pcs.shape[1])])
    cov = covariates.reset_index(drop=True)
    full = fit_outcome_model(np.asarray(outcome), pd.concat([cov, pc_df], axis=1), ordinal)
    reduced = fit_outcome_model(np.asarray(outcome), cov if cov.shape[1] else None, ordinal)
    result: dict[str, Any] = {
        "n": int(len(outcome)),
        "n_components": int(pcs.shape[1]),
        "converged": bool(full.converged and reduced.converged),
        "mcfadden_r2_full": full.mcfadden_r2,
        "mcfadden_r2_covariates": reduced.mcfadden_r2,
    }
    if full.converged and reduced.converged and full.k > reduced.k:
        result["lr_test"] = lr_test(full, reduced)
        tab = coefficient_table(full, alpha)
        result["coefficients"] = {
            str(name): {k: float(v) for k, v in row.items()} for name, row in tab.iterrows()
        }
    return result
