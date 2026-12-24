"""One electrode, groups of electrodes, or all 19, with and without delays? Made-up patients of
signal_measures_check.py. (2026-12-24)   python scripts/checks/signal_electrodes_check.py OUT_FOLDER N JOBS"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import signal_measures_check as M  # noqa: E402
import numpy as np  # noqa: E402
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402

D = M.D
_g = fcluster(linkage(squareform(M.DIST, checks=False), "average"), 5, "maxclust")
GROUPS = [np.flatnonzero(_g == k) for k in np.unique(_g)]  # neighbouring electrodes
USE = [M.NAMES.index(k) for k in ("total", "number of loops", "entropy")]
DESIGNS = ("all 19, no delays", "all 19, 7 delays", "5 groups, 7 delays", "one electrode, 7 delays")


def features(q, t, tg, te):
    f = lambda x, lag, dim, n: np.array(M.loops(D.distances(x, lag, dim, n)))[USE]
    return [f(q, 1, 1, 300), f(q, t, 7, 300), np.mean([f(q[g], a, 7, 300) for g, a in zip(GROUPS, tg)], axis=0),
            np.mean([f(q[[e]], a, 7, 150) for e, a in enumerate(te)], axis=0)]  # fmt: skip


def one(args):
    seed, folder = args
    f = Path(folder) / f"{seed}.npz"
    if f.exists():
        return
    halves, lock, g = M.patient(seed)
    d, s, o = [], [], []
    for x in halves:
        z = D.standardise(x)
        a = (D.embedding_delay(z), [D.embedding_delay(z[:, k]) for k in GROUPS], [D.embedding_delay(z[:, [e]]) for e in range(19)])
        d.append([features(q, *a) for q in z[:4]])
        s.append([np.mean([features(D.surrogate(q, g), *a) for _ in range(2)], axis=0) for q in z[:4]])
        o.append(np.r_[M.spatial_measures(x, M.FS), M.general(x)])
    r = np.random.default_rng([11, seed])  # the first draws of M.patient: rhythm strength, bursts, discharges
    r.uniform(size=2), r.uniform(size=2)
    w = r.gamma(1.0, 0.7) + r.gamma(0.8, 0.6)
    r.uniform(size=2), [r.integers(19) for _ in range(2)]
    for _ in range(2):
        r.uniform(0, 0.8, 19), r.integers(0, 2)
    bs, _, pd = r.random() < 0.2, r.uniform(), r.random() < 0.15
    r.uniform()
    assert abs(r.random() - lock) < 1e-9
    np.savez(f, d=d, s=s, o=o, lock=lock, strong=(w > 1) and not bs and not pd)


if __name__ == "__main__":
    from multiprocessing import Pool

    from scipy.stats import spearmanr

    folder, n, jobs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    os.makedirs(folder, exist_ok=True)
    with Pool(jobs) as p:
        list(p.imap_unordered(one, [(i, folder) for i in range(1000, 1000 + n)]))
    from eegtda.milestone1 import best_r2

    q = [np.load(Path(folder) / f"{i}.npz") for i in range(1000, 1000 + n)]
    o, d, s = (np.array([a[k] for a in q], dtype=float) for k in ("o", "d", "s"))
    lock, strong = np.array([float(a["lock"]) for a in q]), np.array([bool(a["strong"]) for a in q])
    print(f"{n} made-up patients; wave shape in the {strong.sum()} with strong rhythms and no bursts; groups {[len(g) for g in GROUPS]}")
    print(f"{'design':26s}{'measure':17s}{'raw: repeatable':>16s}{'unique':>8s}{'slow EEG':>10s} | {'minus surr.: repeatable':>23s}{'unique':>8s}{'wave shape':>12s}")
    for k, name in enumerate(DESIGNS):
        for j, m in enumerate(("total", "number of loops", "entropy")):
            out = []
            for y in (d.mean(axis=2)[:, :, k, j], (d - s).mean(axis=2)[:, :, k, j]):
                r = np.corrcoef(y.T)[0, 1]
                u = 1 - np.mean([best_r2(y[:, 1], o[:, 0]), best_r2(y[:, 0], o[:, 1])]) / r if r > 0.15 else np.nan
                out += [2 * r / (1 + r), u, y.mean(axis=1)]
            print(f"{name:26s}{m:17s}{out[0]:16.2f}{out[1]:8.2f}{spearmanr(out[2], o.mean(axis=1)[:, 28])[0]:+10.2f} | "
                  f"{out[3]:23.2f}{out[4]:8.2f}{spearmanr(out[5][strong], lock[strong])[0]:+12.2f}")  # fmt: skip
