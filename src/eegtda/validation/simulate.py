"""Stage 8 simulator: synthetic Stage 9 patient tables that match the pilot (pipeline v2).

On a normal scale, per patient:
  B  ~ N(0, R_bb)                      clique counts, bm_ measures, nu_ covariates (pilot correlations)
  y  = B b + u + e                     readout; b = R_bb^-1 r_by reproduces its pilot correlations with
                                       B; e = measurement noise with variance 1 - reliability (capped so
                                       that u keeps some variance); u = the readout's stable part that
                                       B does not explain
Then the readout is mapped to its pilot marginal through its quantiles (rounded if it is a count).

The outcome is an ordinal latent L = size * S + logistic noise, cut so that the groups have exactly
the specified sizes. S, standardised, is what the scenario links to outcome:
  null        nothing (S = 0)
  nuisance    the nu_ covariates (their standardised mean): the adjusted tests must ignore it
  classical   the comparator most correlated with the readout: the primary test may see it through
              the readout, the incremental test must not credit it
  latent      the TRUE value T of that comparator's construct, which the comparator measures with
              its split-half reliability rho (T = sqrt(rho) B_j + sqrt(1 - rho) eta) and the readout
              tracks through T (same covariances as before): residual confounding. Adjusting for an
              error-prone comparator removes only part of T, so the incremental test can credit the
              readout for T (Westfall and Yarkoni 2016). Its rejection rate says how far an
              incremental result can be read as "beyond the classical construct".
  unique      u: what Stage 9 should find and credit

The signal-quality adjusters (spec.adjusters, Stage 9's stats.snr_adjusters) enter the incremental
test's M0 as restricted cubic splines, as in Stage 9 (stats/data._adjusters): the linear term only
for a column that is not already a comparator or covariate (spec.adjuster_only, which is never a
comparator). The splines are built on the simulated normal-scale values: the degrees of freedom are
Stage 9's, the shape of the marginal is not (it does not matter for the test's size).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr

from eegtda.stats.data import AnalysisData, make_strata
from eegtda.stats.splines import rcs_basis, rcs_knots
from eegtda.validation.spec import CohortSpec

SCENARIOS = ("null", "nuisance", "classical", "latent", "unique")


def _psd(c: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh((c + c.T) / 2)
    c2 = (v * np.maximum(w, 1e-6)) @ v.T
    d = np.sqrt(np.diag(c2))
    return c2 / np.outer(d, d)


def readout_parts(spec: CohortSpec) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(R_bb, b, var u, var e) on the normal scale."""
    r = _psd(spec.block_corr)
    b = np.linalg.solve(r, spec.corr_readout)
    explained = float(np.clip(spec.corr_readout @ b, 0.0, 0.98))
    resid = 1.0 - explained
    v_e = min(1.0 - spec.reliability, 0.9 * resid)
    return r, b, resid - v_e, v_e


def to_marginal(y: np.ndarray, spec: CohortSpec) -> np.ndarray:
    """Normal-scale values -> the pilot marginal (quantile interpolation, rounded for counts)."""
    p = ndtr((y - y.mean()) / max(y.std(), 1e-12))
    out = np.interp(p, spec.quantile_levels, spec.quantiles)
    return np.round(out) if spec.is_count else out


def latent_column(spec: CohortSpec) -> int:
    """The comparator most correlated with the readout (classical and latent scenarios)."""
    comp_cols = set(spec.comparator_columns())
    comp = [i for i, c in enumerate(spec.block_columns) if c in comp_cols]
    return comp[int(np.argmax(np.abs(spec.corr_readout[comp])))]


def simulate(spec: CohortSpec, scenario: str, size: float, rng: np.random.Generator,
             comparator_reliability: float = 0.8) -> AnalysisData:  # fmt: skip
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {SCENARIOS}")
    n = spec.n
    r, b, v_u, v_e = readout_parts(spec)
    blk = rng.multivariate_normal(np.zeros(len(spec.block_columns)), r, size=n)
    j = latent_column(spec)
    shared = blk @ b
    if scenario == "latent":
        rel = spec.block_reliability[j] if j < len(spec.block_reliability) else None
        rho = float(np.clip(rel if rel is not None else comparator_reliability, 0.05, 0.999))
        t = np.sqrt(rho) * blk[:, j] + np.sqrt(1 - rho) * rng.normal(size=n)
        shared = (
            shared - b[j] * blk[:, j] + b[j] / np.sqrt(rho) * t
        )  # readout tracks T, same covariances
        v_u = max(v_u - b[j] ** 2 * (1 - rho) / rho, 1e-9)
    u = rng.normal(0, np.sqrt(max(v_u, 1e-9)), n)
    y = shared + u + rng.normal(0, np.sqrt(v_e), n)
    cols = spec.block_columns
    cov_idx = [cols.index(c) for c in spec.covariates if c in cols]
    comp_idx = [i for i in range(len(cols)) if i not in cov_idx and cols[i] not in spec.adjuster_only]
    if scenario == "null":
        s = np.zeros(n)
    elif scenario == "nuisance":
        s = blk[:, cov_idx].mean(axis=1) if cov_idx else np.zeros(n)
    elif scenario == "classical":
        s = blk[:, j] * np.sign(spec.corr_readout[j])
    elif scenario == "latent":
        s = t * np.sign(spec.corr_readout[j])
    else:
        s = u
    s = (s - s.mean()) / s.std() if s.std() > 0 else s
    latent = size * s + rng.logistic(size=n)
    order = np.argsort(latent, kind="stable")
    sizes = [spec.groups[g] for g in ("CPC 1-2", "CPC 3", "CPC 4-5")]
    group = np.empty(n, dtype=int)
    group[order] = np.repeat(np.arange(3), sizes)
    cpc = np.array([1, 3, 5])[group]
    covs = pd.DataFrame(blk[:, cov_idx], columns=[cols[i] for i in cov_idx])
    comps = pd.DataFrame(blk[:, comp_idx], columns=[cols[i] for i in comp_idx])
    sex = pd.DataFrame({"sex": rng.choice(["F", "M"], n)})
    adj = pd.DataFrame(index=range(n))
    for c in spec.adjusters:
        x = blk[:, cols.index(c)]
        linear = c in spec.adjuster_only
        basis = rcs_basis(x, rcs_knots(x, spec.spline_knots), include_linear=linear)
        for k in range(basis.shape[1]):
            adj[f"{c}_rcs{k + (0 if linear else 1)}"] = basis[:, k]
    return AnalysisData(
        ids=np.array([f"sim{i}" for i in range(n)], dtype=object), cpc=cpc,
        readout=to_marginal(y, spec), siblings={}, covariates=covs, comparators=comps,
        nuisance=covs.copy(), suppression=np.zeros(n), strata=make_strata(sex, 10),
        curves=np.zeros((n, 1)), grid=np.zeros(1), variability=None, key=spec.key,
        meta={"scenario": scenario, "size": size}, adjusters=adj)  # fmt: skip
