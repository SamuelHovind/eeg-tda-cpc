"""Does topology as a whole help to classify outcome beyond ordinary measures? (2026-12-24)

Support vector machine with a radial kernel, CPC 3-5 against 1-2: ordinary measures alone, topology
alone (Betti-1 curve, landscapes, persistence image and single numbers together), and both. One
question per part instead of one per representation. Reported with an interval; never a way to
pass Milestone 1.

Each block (ordinary, topology) is standardised, reduced to the components holding 95 % of its
variance and scaled to the same average distance, so a long block does not drown a short one. The
weight of the topology block (0, 0.3 or 1), the kernel width and the cost are chosen by
cross-validation INSIDE the training folds; weight 0 is the ordinary model, so uninformative
topology can be left out. Scaling, components, settings and the classifier are fitted on training
patients only (ranks and missing values of the ordinary measures are set on all patients, without
outcomes). Scores are ranks within each test fold, averaged over the repeats.

Reading the gain (made-up data, 450 patients, 60 runs each, scripts/checks/svm_false_gain_result.txt):
topology without any information never gave an interval above 0. Topology that measures the SAME thing
as the ordinary measures, but more precisely, did in half of the runs. So a gain shows that topology
helps to classify, not that it holds a new kind of information; that is what Milestone 1's `unique`
is for.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from eegtda.stats.incremental import auroc

WEIGHTS, WIDTHS, COSTS = (0.0, 0.3, 1.0), (0.1, 0.3, 1.0), (0.1, 1.0, 10.0)


def _distances(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Squared distances (train x train, test x train) between whitened components, 2 on average."""
    keep = train.std(axis=0) > 1e-9 * (np.abs(train).max() + 1e-300)
    mu, sd = train[:, keep].mean(axis=0), train[:, keep].std(axis=0)
    a, b = (train[:, keep] - mu) / sd, (test[:, keep] - mu) / sd
    _, s, vt = np.linalg.svd(a, full_matrices=False)
    k = int(np.searchsorted(np.cumsum(s**2) / (s**2).sum(), 0.95)) + 1
    w = vt[:k].T / s[:k] * np.sqrt(len(a))
    a, b = a @ w, np.clip(b @ w, -5, 5)
    sq = lambda p: np.maximum((p**2).sum(1)[:, None] + (a**2).sum(1) - 2 * p @ a.T, 0) / k  # noqa: E731
    return sq(a), sq(b)


def _fold(
    blocks: list[np.ndarray],
    weights: tuple,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Rank scores (0-1) of the test patients."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.svm import SVC

    d = [_distances(b[train], b[test]) for b in blocks]
    inner = list(StratifiedKFold(4, shuffle=True, random_state=seed).split(train, y[train]))
    svm = lambda c: SVC(C=c, kernel="precomputed", class_weight="balanced")  # noqa: E731
    best, pick = -1.0, None
    for w in weights:
        tr, te = (d[0][i] + (w * d[1][i] if len(d) > 1 else 0) for i in range(2))
        for g in WIDTHS:
            k = np.exp(-g * tr)
            for c in COSTS:
                score = np.mean([auroc(y[train][b], svm(c).fit(k[np.ix_(a, a)], y[train][a]).decision_function(k[np.ix_(b, a)]))
                                 for a, b in inner])  # fmt: skip
                if score > best + 1e-9:
                    best, pick = score, (k, np.exp(-g * te), c)
    k, kt, c = pick
    f = svm(c).fit(k, y[train]).decision_function(kt)
    return (np.argsort(np.argsort(f)) + 0.5) / len(f)


def compare(ordinary: np.ndarray, topology: np.ndarray, y: np.ndarray, seed: int, n_splits: int = 5,
            n_repeats: int = 5, n_boot: int = 2000) -> dict[str, Any]:  # fmt: skip
    """AUROC in patients not used to fit: ordinary, topology, both, and the gain of both over
    ordinary, with 95 % patient-bootstrap intervals. y: 1 = CPC 3-5, 0 = CPC 1-2."""
    from sklearn.model_selection import StratifiedKFold

    y = np.asarray(y, dtype=int)
    models = {
        "ordinary": ([ordinary], (0.0,)),
        "topology": ([topology], (0.0,)),
        "both": ([ordinary, topology], WEIGHTS),
    }
    s = {m: np.zeros((n_repeats, y.size)) for m in models}
    for r in range(n_repeats):
        for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed % 2**31 + r).split(
            ordinary, y
        ):
            for m, (blocks, w) in models.items():
                s[m][r, te] = _fold(blocks, w, y, tr, te, r)
    p = {m: v.mean(axis=0) for m, v in s.items()}
    rng, pos, neg = np.random.default_rng(seed), np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    est = {m: auroc(y, v) for m, v in p.items()}
    boot = {m: np.empty(n_boot) for m in p}
    for b in range(n_boot):
        i = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
        for m, v in p.items():
            boot[m][b] = auroc(y[i], v[i])
    ci = lambda v: [float(x) for x in np.quantile(v, [0.025, 0.975])]  # noqa: E731
    out: dict[str, Any] = {"n": int(y.size), "n_cpc_3_5": int(pos.size), "ordinary_measures": int(ordinary.shape[1]),
                           "topology_numbers": int(topology.shape[1])}  # fmt: skip
    out.update({m: {"auroc": float(est[m]), "ci": ci(boot[m])} for m in p})
    out["gain"] = {
        "estimate": float(est["both"] - est["ordinary"]),
        "ci": ci(boot["both"] - boot["ordinary"]),
    }
    return out
