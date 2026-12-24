"""Do whole diagrams (Betti curve, landscapes, persistence image, statistics) in an SVM find more
than single numbers? Made-up patients of signal_measures_check.py, no real data. (2026-12-24)

    python scripts/checks/signal_vectors_check.py run  OUT_FOLDER FIRST LAST JOBS
    python scripts/checks/signal_vectors_check.py eval OUT_FOLDER

Two made-up outcomes: `slow` (spectral slope, which ordinary measures see) and `shape` (wave shape
at the same spectrum, which they do not). An honest topological method should add for `shape`.
"""

import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import signal_measures_check as M  # noqa: E402  (sets the path to src and one thread per job)
import numpy as np  # noqa: E402

D = M.D
GRID = np.linspace(0.02, 1.5, 40)  # radius in median distances
PX, PY = np.linspace(0.1, 1.4, 12), np.linspace(0.02, 0.8, 10)  # birth, length
KINDS = {"Betti curve": 40, "landscapes 1-3": 120, "persistence image": 120, "statistics": 18, "entropy": 1}


def vectors(b):
    """Betti curve, first three landscapes, persistence image (weight = length), statistics, entropy."""
    if len(b) < 3:
        return np.zeros(sum(KINDS.values()))
    x, mid = b[:, 1] - b[:, 0], b.mean(axis=1)
    betti = ((b[:, :1] <= GRID) & (b[:, 1:] > GRID)).sum(axis=0)
    tent = np.maximum(np.minimum(GRID - b[:, :1], b[:, 1:] - GRID), 0)
    land = -np.sort(-tent, axis=0)[:3]
    img = (x[:, None, None] * np.exp(-((b[:, 0, None, None] - PX[:, None]) ** 2) / (2 * 0.08**2)
                                     - ((x[:, None, None] - PY) ** 2) / (2 * 0.05**2))).sum(axis=0)  # fmt: skip
    p = x / x.sum()
    s = [f(v) for v in (x, mid) for f in (np.mean, np.std, np.min, np.max, *(lambda v, q=q: np.percentile(v, q) for q in (10, 25, 50, 75)))]
    return np.r_[betti, land.ravel(), img.ravel(), s, len(x), x.sum(), -(p * np.log(p)).sum()]


def cloud(seg, t, n):
    d = D.distances(seg, t, 7, n)
    return vectors(D.bars(d) / np.median(d[np.triu_indices(len(d), 1)]))


def one(args):
    seed, folder = args
    f = Path(folder) / f"{seed}.npz"
    if f.exists():
        return
    halves, lock, g = M.patient(seed)
    out = {k: [] for k in ("joint", "joint_s", "one", "one_s", "ordinary")}
    for x in halves:
        z = D.standardise(x)
        t, te = D.embedding_delay(z), [D.embedding_delay(z[:, [e]]) for e in range(19)]
        for i, q in enumerate(z[:8]):
            s = [D.surrogate(q, g) for _ in range(2)]
            out["joint"].append(cloud(q, t, 300))
            out["joint_s"].append(cloud(s[0], t, 300))
            if i < 4:
                each = lambda r: np.mean([cloud(r[[e]], te[e], 150) for e in range(19)], axis=0)  # noqa: B023
                out["one"].append(each(q))
                out["one_s"].append(np.mean([each(r) for r in s], axis=0))
        out["ordinary"].append(np.r_[M.spatial_measures(x, M.FS), M.general(x)])
    r = np.random.default_rng([11, seed])  # the same first draws as in M.patient
    r.uniform(0.4, 1.6)
    np.savez(f, lock=lock, slope=r.uniform(0.80, 0.985), **{k: np.mean(v, axis=0).astype(np.float32) for k, v in out.items()})


def auc(x_ord, x_top, y):
    """Mean out-of-fold AUROC and its SD over repeats, SVM (radial), settings chosen inside the folds."""
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    parts, x, k = [], [], 0
    for name, v in (("ordinary", x_ord), ("topology", x_top)):
        if v is not None:
            n = v.shape[1]
            steps = [StandardScaler()] + ([PCA(0.95), StandardScaler()] if n > 5 else [])
            parts.append((name, make_pipeline(*steps), list(range(k, k + n))))
            x.append(v)
            k += n
    x, out = np.hstack(x), []
    for rep in range(4):
        m = make_pipeline(ColumnTransformer(parts), SVC())
        m = GridSearchCV(m, {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.003]}, scoring="roc_auc", cv=4)
        p = cross_val_predict(m, x, y, cv=StratifiedKFold(5, shuffle=True, random_state=rep), method="decision_function")
        out.append(roc_auc_score(y, p))
    return float(np.mean(out))


def evaluate(folder):
    from joblib import Parallel, delayed

    q = [np.load(f) for f in sorted(glob.glob(f"{folder}/*.npz"))]
    get = lambda k: np.array([a[k] for a in q], dtype=float)
    o, lock, slope = get("ordinary"), get("lock"), get("slope")
    sets, edges = {}, np.cumsum([0, *KINDS.values()])
    for d, name in (("joint", "all 19"), ("one", "one electrode")):
        for lab, v in (("", get(d)), (" - surrogates", get(d) - get(d + "_s"))):
            for i, k in enumerate(KINDS):
                sets[f"{name}{lab}", k] = v[:, edges[i] : edges[i + 1]]
            sets[f"{name}{lab}", "all of them"] = v
    jobs = [(t, None, None) for t in ("slow", "shape")] + [(t, s, c) for t in ("slow", "shape") for s in sets for c in (False, True)]
    y = {"slow": slope > np.median(slope), "shape": lock > np.median(lock)}
    res = Parallel(-1)(delayed(auc)(o if s is None or c else None, None if s is None else sets[s], y[t]) for t, s, c in jobs)
    r = dict(zip(jobs, res))
    print(f"{len(q)} made-up patients. AUROC in patients not used to fit; 0.5 = chance; chance spread about +-0.03 (1 SD)")
    print(f"ordinary measures alone: slow {r['slow', None, None]:.2f}, wave shape {r['shape', None, None]:.2f}")
    print(f"{'':47s}{'slow':>8s}{'+ordinary':>11s}{'shape':>8s}{'+ordinary':>11s}")
    for s in sets:
        print(f"{s[0]:29s}{s[1]:18s}" + "".join(f"{r[t, s, c]:{w}.2f}" for t in ("slow", "shape") for c, w in ((False, 8), (True, 11))))


if __name__ == "__main__":
    if sys.argv[1] == "eval":
        evaluate(sys.argv[2])
    else:
        from multiprocessing import Pool

        folder, first, last, jobs = sys.argv[2], *map(int, sys.argv[3:6])
        os.makedirs(folder, exist_ok=True)
        with Pool(jobs) as p:
            for _ in p.imap_unordered(one, [(i, folder) for i in range(first, last)]):
                pass
