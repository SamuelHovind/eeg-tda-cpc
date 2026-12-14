"""Incremental value: does the readout add to the classical measures and clique counts? (v2)

Two proportional-odds models of the outcome group (CPC 1-2 / 3 / 4-5, or a binary contrast):
  M0: covariates + comparators (bm_ classical measures + clique counts, or their frozen principal
      components: decision comparator_reduction)
  M1: M0 + the readout (standardised, so its odds ratio is per SD)
Reported:
  * likelihood-ratio test of M1 against M0 (1 df). With stats.lr_method = permutation, the null is
    built by Freedman-Lane on the readout: its residual from the M0 design, permuted within
    strata and added back, M1 refitted (M0 does not change).
  * the readout's odds ratio per SD in M1, with a Wald CI
  * out-of-fold discrimination for "worse than CPC 1-2" (P(group >= 1)): repeated stratified K-fold
    (stats.classification n_splits x n_repeats), every scaling fitted in the training fold; per
    patient the mean out-of-fold risk over repeats; AUROC of M0 and M1, their difference with a
    patient bootstrap CI, the ROC on a fixed FPR grid, and calibration (deciles of risk; slope and
    intercept of a logistic recalibration on the logit of the risk; ideal 1 and 0).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from eegtda.stats.association import design, permute_within
from eegtda.stats.ordinal import fit_po, lr_test, risk_at_least

FPR_GRID = np.linspace(0.0, 1.0, 101)


# ---- comparator reduction (decision comparator_reduction) -----------------------------------
@dataclass
class Reduction:
    """Standardisation + principal components of the comparator block, fitted on discovery."""

    mean: np.ndarray
    scale: np.ndarray
    components: np.ndarray  # (k, c)
    columns: list[str]

    def apply(self, c: np.ndarray) -> np.ndarray:
        return ((np.asarray(c, dtype=float) - self.mean) / self.scale) @ self.components.T

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"mean": self.mean.tolist(), "scale": self.scale.tolist(),
                                    "components": self.components.tolist(),
                                    "columns": self.columns}, indent=1))  # fmt: skip

    @classmethod
    def load(cls, path: Path) -> Reduction:
        d = json.loads(Path(path).read_text())
        return cls(
            np.array(d["mean"]), np.array(d["scale"]), np.array(d["components"]), d["columns"]
        )


def fit_reduction(c: np.ndarray, columns: list[str], share: float = 0.90) -> Reduction:
    c = np.asarray(c, dtype=float)
    mean, scale = c.mean(axis=0), c.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    u, s, vt = np.linalg.svd((c - mean) / scale, full_matrices=False)
    explained = np.cumsum(s**2) / np.sum(s**2)
    k = int(np.searchsorted(explained, share) + 1)
    return Reduction(mean, scale, vt[:k], list(columns))


# ---- helpers ------------------------------------------------------------------------------------
def _standardise(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    mu, sd = train.mean(axis=0), train.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return [(a - mu) / sd for a in (train, *others)]


def auroc(y: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney AUROC (ties count one half)."""
    y = np.asarray(y).astype(bool)
    pos, neg = score[y], score[~y]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    ranks = _ranks(np.concatenate([pos, neg]))
    return float((ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(x.size)
    r[order] = np.arange(1, x.size + 1)
    vals, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return (sums / counts)[inv]


def roc_on_grid(y: np.ndarray, score: np.ndarray, fpr_grid: np.ndarray = FPR_GRID) -> np.ndarray:
    """TPR at each FPR of the grid (the best TPR reachable without exceeding that FPR)."""
    y = np.asarray(y).astype(bool)
    thr = np.unique(score)[::-1]
    fpr = np.array([0.0] + [float(np.mean(score[~y] >= t)) for t in thr])
    tpr = np.array([0.0] + [float(np.mean(score[y] >= t)) for t in thr])
    return np.array([tpr[fpr <= f + 1e-12].max() for f in fpr_grid])


def calibration(y: np.ndarray, risk: np.ndarray, n_bins: int = 10) -> dict:
    y = np.asarray(y).astype(int)
    p = np.clip(risk, 1e-6, 1 - 1e-6)
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    bins = [{"n": int((idx == b).sum()), "predicted": float(p[idx == b].mean()),
             "observed": float(y[idx == b].mean())} for b in range(n_bins) if (idx == b).any()]  # fmt: skip
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    try:
        f = fit_po(y, logit, with_se=False)
        slope, intercept = float(f.coef[0]), float(-f.thresholds[0])
    except ValueError:
        slope = intercept = float("nan")
    return {"bins": bins, "slope": slope, "intercept": intercept}


def _folds(y: np.ndarray, k: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Stratified fold labels: each class dealt round-robin after shuffling."""
    fold = np.empty(y.size, dtype=int)
    for c in np.unique(y):
        m = rng.permutation(np.flatnonzero(y == c))
        fold[m] = np.arange(m.size) % k
    return [np.flatnonzero(fold == f) for f in range(k)]


# ---- the analysis -------------------------------------------------------------------------------
def incremental_value(y: np.ndarray, z: np.ndarray, comparators: np.ndarray, readout: np.ndarray,
                      strata: np.ndarray, rng: np.random.Generator, *, n_splits: int = 5,
                      n_repeats: int = 3, n_boot: int = 2000, lr_method: str = "asymptotic",
                      n_perm_lr: int = 1000, reduction: Reduction | None = None,
                      positive_from: int = 1) -> dict:  # fmt: skip
    y = np.asarray(y, dtype=int)
    n = y.size
    z = np.asarray(z, dtype=float).reshape(n, -1)
    c = np.asarray(comparators, dtype=float).reshape(n, -1)
    c = reduction.apply(c) if reduction is not None else c
    r = np.asarray(readout, dtype=float).reshape(n, 1)
    base_raw = np.hstack([z, c])
    keep = base_raw.std(axis=0) > 1e-12
    base_raw = base_raw[:, keep]
    base, rr = _standardise(base_raw)[0], _standardise(r)[0]
    m0 = fit_po(y, base, with_se=False)
    m1 = fit_po(y, np.hstack([base, rr]))
    lr = lr_test(m1, m0)
    out: dict = {"n": int(n), "n_model_columns_m0": int(base.shape[1]),
                 "comparator_columns": int(c.shape[1]), "lr": lr["lr"], "df": lr["df"],
                 "p_asymptotic": lr["p"], "fit_ok": lr["ok"]}  # fmt: skip
    if lr_method == "permutation":
        _, red = design(np.zeros(n), base)
        fitted = red @ np.linalg.lstsq(red, rr, rcond=None)[0]
        resid = rr - fitted
        stats = np.empty(n_perm_lr)
        for i_perm in range(n_perm_lr):
            rb = fitted + resid[permute_within(strata, rng)]
            stats[i_perm] = 2.0 * (fit_po(y, np.hstack([base, rb]), with_se=False).ll - m0.ll)
        out["p"] = float((1 + np.sum(stats >= lr["lr"] - 1e-9)) / (1 + n_perm_lr))
        out["p_method"] = "permutation"
    else:
        out["p"], out["p_method"] = lr["p"], "asymptotic"
    b, se = float(m1.coef[-1]), float(m1.se[-1])
    out["odds_ratio_per_sd"] = {"estimate": float(np.exp(b)),
                                "ci": [float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))]
                                if np.isfinite(se) else [None, None]}  # fmt: skip

    # out-of-fold risk of group >= positive_from
    yb = (y >= positive_from).astype(int)
    k = int(min(n_splits, np.bincount(y).min()))
    oof = {"M0": np.zeros((n_repeats, n)), "M1": np.zeros((n_repeats, n))}
    aucs: dict[str, list[float]] = {"M0": [], "M1": []}
    if k >= 2:
        for rep in range(n_repeats):
            for test in _folds(y, k, rng):
                train = np.setdiff1d(np.arange(n), test)
                if np.unique(y[train]).size < np.unique(y).size:
                    continue
                btr, bte = _standardise(base_raw[train], base_raw[test])
                rtr, rte = _standardise(r[train], r[test])
                f0 = fit_po(y[train], btr, with_se=False)
                f1 = fit_po(y[train], np.hstack([btr, rtr]), with_se=False)
                oof["M0"][rep, test] = risk_at_least(f0, bte, positive_from)
                oof["M1"][rep, test] = risk_at_least(f1, np.hstack([bte, rte]), positive_from)
            for m in ("M0", "M1"):
                aucs[m].append(auroc(yb, oof[m][rep]))
        mean_risk = {m: v.mean(axis=0) for m, v in oof.items()}
        boot = np.full(n_boot, np.nan)
        pos, neg = np.flatnonzero(yb == 1), np.flatnonzero(yb == 0)
        for i in range(n_boot):
            idx = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
            boot[i] = auroc(yb[idx], mean_risk["M1"][idx]) - auroc(yb[idx], mean_risk["M0"][idx])
        models = {}
        for m in ("M0", "M1"):
            a = auroc(yb, mean_risk[m])
            ab = np.array([auroc(yb[idx], mean_risk[m][idx]) for idx in
                           (np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
                            for _ in range(min(n_boot, 500)))])  # fmt: skip
            models[m] = {"auc": a, "auc_ci": [float(np.quantile(ab, 0.025)), float(np.quantile(ab, 0.975))],
                         "auc_per_repeat": aucs[m], "tpr": roc_on_grid(yb, mean_risk[m]).tolist()}  # fmt: skip
        d = models["M1"]["auc"] - models["M0"]["auc"]
        ok = boot[np.isfinite(boot)]
        out["discrimination"] = {
            "positive": "groups >= " + str(positive_from), "folds": k, "repeats": n_repeats,
            "models": models, "fpr": FPR_GRID.tolist(),
            "delta_auc": {"estimate": float(d), "ci": [float(np.quantile(ok, 0.025)),
                                                       float(np.quantile(ok, 0.975))]},
            "calibration": {m: calibration(yb, mean_risk[m]) for m in ("M0", "M1")},
        }  # fmt: skip
    else:
        out["discrimination"] = {"available": False, "reason": "a group is smaller than 2 patients"}
    return out
