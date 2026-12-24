"""Does a long list of ordinary measures shrink `unique` by itself? (2026-12-24, made-up data)

    python scripts/checks/ordinary_list_check.py signal OUT_FOLDER   # needs signal_measures_check.py's patients
    python scripts/checks/ordinary_list_check.py coupling
"""

import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import signal_measures_check as M  # noqa: E402
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from eegtda.milestone1 import STRUCTURE, best_r2, structure  # noqa: E402
from eegtda.topology.m1 import bar_ranks  # noqa: E402


def unique(y, c):
    r = np.corrcoef(y.T)[0, 1]
    return 1 - np.mean([best_r2(y[:, 1], c[:, 0]), best_r2(y[:, 0], c[:, 1])]) / r


def signal(folder):
    q = [np.load(f) for f in sorted(glob.glob(f"{folder}/*.npz"))]
    o, g, n, j = np.array([a["ordinary"] for a in q], float), np.random.default_rng(5), len(q), M.NAMES.index("total")
    raw = np.array([a["one"][..., j].mean(1) for a in q], float)
    z = lambda y: (y - y.mean()) / y.std()
    own, base = z(g.normal(size=n)), z(raw.mean(1))
    plant = lambda s: (np.sqrt(1 - s) * base + np.sqrt(s) * own)[:, None] + 0.3 * g.normal(size=(n, 2))
    noise = lambda k: np.concatenate([o, g.normal(size=(n, 1, k)) + 0.3 * g.normal(size=(n, 2, k))], axis=2)
    ys = {"raw total": raw, "total - surrogates": raw - np.array([a["one_s"][..., j].mean((1, 2)) for a in q]),
          "planted 40 % own": plant(0.4), "planted 30 % own": plant(0.3), "planted 0 % own": plant(0.0)}  # fmt: skip
    lists = {"slow share": o[:, :, 28:29], "9 band shares": o[:, :, 28:37], "18 general": o[:, :, 28:], "all 46": o,
             "46 + 30 irrelevant": noise(30), "46 + 100 irrelevant": noise(100)}  # fmt: skip
    r = np.reshape(Parallel(-1)(delayed(unique)(y, c) for y in ys.values() for c in lists.values()), (len(ys), -1))
    print(f"{n} patients, one electrode at a time; share counted as unique\n{'':22s}" + "".join(f"{k:>21s}" for k in lists))
    for k, v in zip(ys, r):
        print(f"{k:22s}" + "".join(f"{x:21.2f}" for x in v))


def network(i):
    g = np.random.default_rng([3, i])
    ring, nodes = np.zeros((19, 19)), g.permutation(19)[: g.integers(5, 9)]
    for a, b in zip(nodes, np.roll(nodes, 1)):
        ring[a, b] = ring[b, a] = 1
    c, e = g.integers(0, 4, 19), g.normal(size=(19, 19))
    z = g.uniform(0, 3) * ring + g.uniform(0, 1.5) * (c[:, None] == c) + (e + e.T) / 2**0.5

    def loops(x):
        d = bar_ranks(x)
        v = (d[:, 1] - d[:, 0]) / 171
        return [np.log(d[:, 1] / d[:, 0]).max(), v.sum(), -(v / v.sum() * np.log(v / v.sum())).sum()] if len(d) else [0.0] * 3

    y, o = [], []
    for _ in range(2):
        x = z[np.triu_indices(19, 1)] + 0.35 * g.normal(size=171)
        y.append(np.mean([loops(x + 0.35 * g.normal(size=171)) for _ in range(20)], axis=0))
        w = 0.02 * (x - x.min()) - 0.03
        o.append(structure(w, w, 3))
    return y, o


def coupling():
    r = Parallel(-1)(delayed(network)(i) for i in range(500))
    y, o = np.array([a[0] for a in r]), np.nan_to_num(np.array([a[1] for a in r]))
    cliques = [STRUCTURE.index(k) for k in ("triangles", "four_cliques")]
    rest = [k for k in range(len(STRUCTURE)) if k not in cliques]
    print("500 made-up networks: unique without | with triangle and 4-clique counts on the list")
    for j, n in enumerate(("longest", "total", "entropy")):
        print(f"{n:10s}{unique(y[:, :, j], o[:, :, rest]):.2f} | {unique(y[:, :, j], o):.2f}")


if __name__ == "__main__":
    signal(sys.argv[2]) if sys.argv[1] == "signal" else coupling()
