"""Second part of signal_measures_check.py: is the wave-shape control detectable, and what drives
`data - surrogates`? Usage: python scripts/checks/signal_measures_control.py OUT_FOLDER"""

import glob
import os
import sys

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import signal_measures_check as M  # noqa: E402


def info(seed):
    """Burst suppression, discharges, lock, rhythm strength, direct phase coupling (2 halves)."""
    g = np.random.default_rng([11, seed])  # repeats the first draws of M.patient
    g.uniform(0.4, 1.6), g.uniform(0.80, 0.985)
    f = [g.uniform(1.5, 8), g.uniform(3, 12)]
    w, _ = [g.gamma(1.0, 0.7), g.gamma(0.8, 0.6)], [g.uniform(0.95, 0.997) for _ in f]
    top = [g.integers(19) for _ in f]
    for _ in f:
        g.uniform(0, 0.8, 19), g.integers(0, 2)
    bs, _, pd, _, lock = g.random() < 0.2, g.uniform(0.2, 0.45), g.random() < 0.15, g.uniform(0.7, 2), g.random()
    halves, check, _ = M.patient(seed)
    assert abs(check - lock) < 1e-9
    out = []
    for x in halves:
        s, v = np.fft.rfft(x * np.hanning(M.T), axis=2), []
        for k in range(2):
            i = int(round(f[k] * 5))
            c = s[:, :, i - 1 : i + 2] ** 2 * np.conj(s[:, :, 2 * i - 2 : 2 * i + 3 : 2])
            v.append((np.abs(c.sum(axis=(0, 2))) / np.abs(c).sum(axis=(0, 2)))[top[k]])
        out.append(np.average(v, weights=w))
    return bs, pd, lock, sum(w), out


if __name__ == "__main__":
    files = sorted(glob.glob(f"{sys.argv[1]}/*.npz"), key=lambda f: int(os.path.basename(f)[:-4]))
    rows = Parallel(-1)(delayed(info)(int(os.path.basename(f)[:-4])) for f in files)
    bs, pd, lock, w = (np.array([r[k] for r in rows]) for k in range(4))
    direct, plain = np.array([r[4] for r in rows]).mean(axis=1), ~bs & ~pd
    strong = plain & (w > 1)
    rho = lambda a, b: spearmanr(a, b)[0]
    print(f"plain {plain.sum()}, bursts {bs.sum()}, discharges {pd.sum()}, plain with strong rhythms {strong.sum()}")
    print(f"direct phase-coupling measure against the planted wave shape: {rho(direct[w > 1], lock[w > 1]):.2f} (strong rhythms)")
    q = [np.load(f) for f in files]
    print(f"{'data - surrogates':20s}{'measure':28s}{'repeatable, all':>16s}{'plain only':>12s}{'wave shape':>12s}{'bursts, SD':>12s}")
    for key, name in (("joint", "all 19"), ("band", "all 19, 4-13 Hz"), ("one", "one electrode")):
        e = (np.array([a[key] for a in q]) - np.array([a[key + "_s"] for a in q]).mean(axis=3)).mean(axis=2)
        for j, n in enumerate(M.NAMES):
            y, m = e[..., j], e[..., j].mean(axis=1)
            r = [2 * c / (1 + c) for c in (np.corrcoef(y[s].T)[0, 1] for s in (np.ones(len(y), bool), plain))]
            print(f"{name:20s}{n:28s}{r[0]:16.2f}{r[1]:12.2f}{rho(m[strong], lock[strong]):+12.2f}{(m[bs].mean() - m[plain].mean()) / m[plain].std():+12.1f}")
