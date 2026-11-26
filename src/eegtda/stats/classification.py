"""Held-out classification benchmark: how well do the groups separate on patients the model has
never seen, and does topology add to the classical benchmarks?

This is a BENCHMARK of the group difference, not a prognostic tool. Design rules:

* One row per patient (patient = unit of inference); folds are patient-level by construction.
* Three feature sets compared on IDENTICAL folds:
  ``benchmarks`` (covariates + classical patient benchmarks), ``topology`` (landscape PCs), and
  ``combined``. Topology alone proves little (it largely recovers spread / dimension / amplitude);
  the quantity that matters is the paired gain of ``combined`` over ``benchmarks``.
* Everything fitted from data (scaling, PCA, hyperparameters) is fitted inside the training fold;
  hyperparameters come from an inner CV. Nothing is tuned on the held-out fold.
* Controls: label permutation (leakage check: AUROC must collapse to 0.5) and a shuffled-topology
  null that keeps each patient's benchmarks and outcome but exchanges topology between patients
  with similar benchmark profiles (is the gain more than expected from topology that merely tracks
  the benchmarks?).
* Leave-one-hardware-layout-out CV is the robustness check that stands in for held-out sites.
* Sensitivity at fixed specificity is a descriptive readout only (threshold taken from the same
  out-of-fold scores, so it is optimistic) and is not a prognostic claim.

The positive class is the WORSE outcome (e.g. CPC 3-5). Out-of-fold scores are decision values;
the AUROC is computed on scores pooled over folds within a repeat and the reported estimate uses
scores averaged over repeats. Bootstrap CIs resample patients and condition on the CV procedure
(they do not include training-set variability).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    LeaveOneGroupOut,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from eegtda.config import ClassificationCfg
from eegtda.utils.compat import zip_strict

FEATURE_SETS = ("benchmarks", "topology", "combined")
MODELS = ("logistic", "linear_svm", "rbf_svm")


class RBFSVM(BaseEstimator, ClassifierMixin):
    """RBF SVM whose gamma is ``gamma_mult / n_features`` (so one grid works for any input width)."""

    def __init__(self, C: float = 1.0, gamma_mult: float = 1.0):
        self.C = C
        self.gamma_mult = gamma_mult

    def fit(self, x: np.ndarray, y: np.ndarray) -> RBFSVM:
        self.svc_ = SVC(C=self.C, kernel="rbf", gamma=self.gamma_mult / x.shape[1], class_weight="balanced")
        self.svc_.fit(x, y)
        self.classes_ = self.svc_.classes_
        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        return self.svc_.decision_function(x)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.svc_.predict(x)


def _classifier(name: str) -> tuple[BaseEstimator, dict[str, list[Any]]]:
    if name == "logistic":
        est = LogisticRegression(max_iter=2000, class_weight="balanced")
        return est, {"clf__C": [1e-3, 1e-2, 1e-1, 1.0, 10.0]}
    if name == "linear_svm":
        return LinearSVC(max_iter=20000, class_weight="balanced"), {"clf__C": [1e-3, 1e-2, 1e-1, 1.0]}
    if name == "rbf_svm":
        return RBFSVM(), {"clf__C": [0.1, 1.0, 10.0], "clf__gamma_mult": [0.3, 1.0, 3.0]}
    raise ValueError(f"Unknown model {name!r}; choose from {MODELS}")


@dataclass(frozen=True)
class FeatureBlocks:
    """Matrices aligned by patient. ``benchmarks`` includes the covariates."""

    benchmarks: np.ndarray  # (n, p)
    topology: np.ndarray  # (n, F) block-scaled, weighted landscape vectors

    def matrix(self, which: str) -> np.ndarray:
        if which == "benchmarks":
            return self.benchmarks
        if which == "topology":
            return self.topology
        if which == "combined":
            return np.hstack([self.benchmarks, self.topology])
        raise ValueError(which)

    def with_topology(self, topology: np.ndarray) -> FeatureBlocks:
        return FeatureBlocks(self.benchmarks, topology)


def _pca_grid(settings: ClassificationCfg, n_train: int, n_features: int) -> list[int]:
    cap = max(1, min(n_features, n_train - 1))
    grid = sorted({min(int(k), cap) for k in settings.n_pca_grid})
    return grid or [1]


def make_pipeline(
    which: str, model: str, settings: ClassificationCfg, p_bench: int, n_topo: int, n_train: int, seed: int
) -> tuple[Pipeline, dict[str, list[Any]]]:
    """Unfitted pipeline + hyperparameter grid for one feature set and classifier."""
    clf, grid = _classifier(model)
    grid = dict(grid)
    pca_grid = _pca_grid(settings, n_train, n_topo)

    def topo_branch() -> Pipeline:
        return Pipeline(
            [("pca", PCA(n_components=pca_grid[0], svd_solver="randomized", random_state=seed)),
             ("scale", StandardScaler())]
        )

    if which == "benchmarks":
        pre: Any = StandardScaler()
    elif which == "topology":
        pre = topo_branch()
        grid["pre__pca__n_components"] = pca_grid
    else:  # combined: columns [benchmarks | topology]
        pre = ColumnTransformer(
            [("bench", StandardScaler(), list(range(p_bench))),
             ("topo", topo_branch(), list(range(p_bench, p_bench + n_topo)))],
            remainder="drop",
        )
        grid["pre__topo__pca__n_components"] = pca_grid
    return Pipeline([("pre", pre), ("clf", clf)]), grid


def _score(est: Any, x: np.ndarray) -> np.ndarray:
    return np.asarray(est.decision_function(x))


def _fit_fold(
    x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, which: str, model: str,
    settings: ClassificationCfg, p_bench: int, n_topo: int, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    pipe, grid = make_pipeline(which, model, settings, p_bench, n_topo, len(train), seed)
    inner = StratifiedKFold(settings.inner_splits, shuffle=True, random_state=seed)
    search = GridSearchCV(pipe, grid, cv=inner, scoring="roc_auc", n_jobs=1, refit=True)
    search.fit(x[train], y[train])
    return test, _score(search.best_estimator_, x[test])


def out_of_fold_scores(
    blocks: FeatureBlocks, y: np.ndarray, which: str, model: str, settings: ClassificationCfg,
    splits: Sequence[tuple[np.ndarray, np.ndarray]], seed: int, n_jobs: int = 1,
) -> np.ndarray:
    """(n_repeats, n) out-of-fold decision scores. ``splits`` is a flat list of
    (train, test) pairs, n_splits per repeat, shared across feature sets so comparisons are paired."""
    x = blocks.matrix(which)
    p_bench, n_topo = blocks.benchmarks.shape[1], blocks.topology.shape[1]
    done = Parallel(n_jobs=n_jobs)(
        delayed(_fit_fold)(x, y, tr, te, which, model, settings, p_bench, n_topo, seed + i)
        for i, (tr, te) in enumerate(splits)
    )
    n_rep = len(splits) // settings.n_splits
    oof = np.full((n_rep, len(y)), np.nan)
    for i, (test, score) in enumerate(done):
        oof[i // settings.n_splits, test] = score
    return oof


def make_splits(y: np.ndarray, settings: ClassificationCfg, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    counts = np.bincount(y.astype(int))
    if counts.min() < settings.n_splits:
        raise ValueError(
            f"Smallest outcome class has {counts.min()} patients, fewer than n_splits={settings.n_splits}"
        )
    cv = RepeatedStratifiedKFold(n_splits=settings.n_splits, n_repeats=settings.n_repeats, random_state=seed)
    return [(tr, te) for tr, te in cv.split(np.zeros(len(y)), y)]


def sensitivity_at_specificity(y: np.ndarray, score: np.ndarray, specificity: float) -> float:
    """Sensitivity at the threshold giving ``specificity`` among negatives (descriptive, optimistic)."""
    thr = np.quantile(score[y == 0], specificity)
    return float(np.mean(score[y == 1] > thr))


def _auc_ci(y: np.ndarray, score: np.ndarray, n_boot: int, alpha: float, rng: np.random.Generator) -> list[float]:
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], score[idx]))
    return [float(v) for v in np.quantile(vals, [alpha / 2, 1 - alpha / 2])]


def _delta_ci(
    y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, n_boot: int, alpha: float, rng: np.random.Generator
) -> list[float]:
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], s_a[idx]) - roc_auc_score(y[idx], s_b[idx]))
    return [float(v) for v in np.quantile(vals, [alpha / 2, 1 - alpha / 2])]


def shuffle_within_benchmark_neighbourhoods(
    topology: np.ndarray, benchmarks: np.ndarray, group_size: int, rng: np.random.Generator
) -> np.ndarray:
    """Exchange topology rows between patients with similar (standardised) benchmark profiles.

    k-means on the benchmarks gives neighbourhoods of roughly ``group_size`` patients; topology rows
    are permuted within each. Benchmarks and outcomes stay put, so under the null "topology carries
    no information about outcome beyond the benchmarks" the data are (approximately) exchangeable.
    """
    n = benchmarks.shape[0]
    k = max(2, n // max(group_size, 2))
    z = StandardScaler().fit_transform(benchmarks)
    labels = KMeans(n_clusters=k, n_init=3, random_state=int(rng.integers(2**31 - 1))).fit_predict(z)
    out = topology.copy()
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        out[idx] = topology[rng.permutation(idx)]
    return out


def _mean_auc(y: np.ndarray, oof: np.ndarray) -> tuple[float, float]:
    per = np.array([roc_auc_score(y, r) for r in oof])
    return float(per.mean()), float(per.std(ddof=1)) if len(per) > 1 else 0.0


def run_classification(
    blocks: FeatureBlocks,
    y: np.ndarray,
    cpc: np.ndarray,
    strata: np.ndarray | None,
    layout: np.ndarray | None,
    settings: ClassificationCfg,
    n_bootstrap: int,
    alpha: float,
    seed: int,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Run the held-out benchmark. ``y`` is binary (1 = worse outcome); ``cpc`` (1-5) is only used
    for the Spearman readout. The FIRST model in ``settings.models`` is the primary classifier
    and the only one that gets the shuffled-topology null and the layout CV."""
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    splits = make_splits(y, settings, seed)
    results: dict[str, Any] = {
        "n": int(len(y)),
        "n_positive": int(y.sum()),
        "n_splits": settings.n_splits,
        "n_repeats": settings.n_repeats,
        "primary_model": settings.models[0],
        "models": {},
    }
    oof_primary: dict[str, np.ndarray] = {}
    for m_i, model in enumerate(settings.models):
        oof = {w: out_of_fold_scores(blocks, y, w, model, settings, splits, seed, n_jobs) for w in FEATURE_SETS}
        avg = {w: oof[w].mean(axis=0) for w in FEATURE_SETS}
        entry: dict[str, Any] = {"auroc": {}, "spearman_with_cpc": {}, "sensitivity_at_specificity": {}}
        for w in FEATURE_SETS:
            mean, sd = _mean_auc(y, oof[w])
            entry["auroc"][w] = {
                "mean_over_repeats": mean,
                "sd_over_repeats": sd,
                "averaged_scores": float(roc_auc_score(y, avg[w])),
                "ci": _auc_ci(y, avg[w], n_bootstrap, alpha, rng),
            }
            entry["spearman_with_cpc"][w] = float(spearmanr(avg[w], cpc).statistic)
            entry["sensitivity_at_specificity"][w] = sensitivity_at_specificity(y, avg[w], settings.specificity)
        entry["delta_auroc_combined_minus_benchmarks"] = {
            "estimate": entry["auroc"]["combined"]["averaged_scores"] - entry["auroc"]["benchmarks"]["averaged_scores"],
            "ci": _delta_ci(y, avg["combined"], avg["benchmarks"], n_bootstrap, alpha, rng),
        }
        results["models"][model] = entry
        if m_i == 0:
            oof_primary = oof

    primary = settings.models[0]
    # shuffled-topology null for the paired gain (primary classifier; first repeat's folds only)
    one = settings.n_splits
    obs0 = roc_auc_score(y, oof_primary["combined"][0]) - roc_auc_score(y, oof_primary["benchmarks"][0])
    null = []
    for _ in range(settings.n_null):
        shuffled = shuffle_within_benchmark_neighbourhoods(blocks.topology, blocks.benchmarks, 25, rng)
        b = blocks.with_topology(shuffled)
        s = out_of_fold_scores(b, y, "combined", primary, settings, splits[:one], seed, n_jobs)
        null.append(roc_auc_score(y, s[0]) - roc_auc_score(y, oof_primary["benchmarks"][0]))
    null_arr = np.array(null)
    results["shuffled_topology_null"] = {
        "observed_delta_first_repeat": float(obs0),
        "null_mean": float(null_arr.mean()) if null else None,
        "null_sd": float(null_arr.std(ddof=1)) if len(null) > 1 else None,
        "p": float((1 + np.sum(null_arr >= obs0)) / (len(null) + 1)) if null else None,
        "n_null": len(null),
    }
    results["label_permutation"] = label_permutation_check(blocks, y, strata, settings, primary, seed, n_jobs)
    if layout is not None:
        results["leave_one_layout_out"] = leave_one_layout_out(blocks, y, layout, settings, primary, seed, n_jobs)
    return results


def label_permutation_check(
    blocks: FeatureBlocks, y: np.ndarray, strata: np.ndarray | None, settings: ClassificationCfg,
    model: str, seed: int, n_jobs: int, n_draws: int = 5,
) -> dict[str, Any]:
    """Leakage check: with the outcome permuted (within strata) every feature set must score ~0.5."""
    from eegtda.stats.curves import permutation_chunks

    rng = np.random.default_rng(seed + 1)
    out: dict[str, list[float]] = {w: [] for w in FEATURE_SETS}
    perms = next(permutation_chunks(y, strata, n_draws, rng, chunk=n_draws))
    for yp in perms:
        sp = make_splits(yp, settings, seed)[: settings.n_splits]
        for w in FEATURE_SETS:
            s = out_of_fold_scores(blocks, yp, w, model, settings, sp, seed, n_jobs)
            out[w].append(float(roc_auc_score(yp, s[0])))
    return {w: {"mean": float(np.mean(v)), "max": float(np.max(v)), "n": len(v)} for w, v in out.items()}


def leave_one_layout_out(
    blocks: FeatureBlocks, y: np.ndarray, layout: np.ndarray, settings: ClassificationCfg,
    model: str, seed: int, n_jobs: int, min_patients: int = 30,
) -> dict[str, Any]:
    """Train on all other hardware layouts, test on the held-out layout (stand-in for held-out sites).

    Layouts with fewer than ``min_patients`` patients or a single outcome class are pooled out of
    the test role (they stay in training). Reports the pooled AUROC of the held-out scores and the
    per-layout AUROCs.
    """
    layout = np.asarray(layout).astype(str)
    sizes = pd.Series(layout).value_counts()
    testable = [lab for lab, c in sizes.items() if c >= min_patients and len(np.unique(y[layout == lab])) == 2]
    if len(testable) < 2:
        return {"available": False, "reason": "fewer than two layouts large enough with both outcome classes"}
    groups = np.where(np.isin(layout, testable), layout, "__train_only__")
    folds = []
    for tr, te in LeaveOneGroupOut().split(np.zeros(len(y)), y, groups):
        if groups[te[0]] != "__train_only__":
            folds.append((tr, te))
    res: dict[str, Any] = {"available": True, "layouts_tested": len(folds), "auroc": {}, "per_layout": {}}
    for w in FEATURE_SETS:
        x = blocks.matrix(w)
        p_bench, n_topo = blocks.benchmarks.shape[1], blocks.topology.shape[1]
        done = Parallel(n_jobs=n_jobs)(
            delayed(_fit_fold)(x, y, tr, te, w, model, settings, p_bench, n_topo, seed + i)
            for i, (tr, te) in enumerate(folds)
        )
        pooled_y, pooled_s = [], []
        for (test, score), (_, te) in zip_strict(done, folds):
            pooled_y.append(y[test])
            pooled_s.append(score)
            res["per_layout"].setdefault(str(groups[te[0]]), {})[w] = float(roc_auc_score(y[test], score))
        res["auroc"][w] = float(roc_auc_score(np.concatenate(pooled_y), np.concatenate(pooled_s)))
    return res
