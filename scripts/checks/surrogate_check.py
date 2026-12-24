"""Do the signal measures give zero for linear signals, and what is left otherwise? Made-up patients.
(2026-12-24)   python scripts/checks/surrogate_check.py OUT_FOLDER JOBS

Part 1: purely linear patients (random slope and rhythms). Data minus surrogates should be zero and
NOT repeatable. `before` = surrogates of all electrodes at once without end matching (never used on
real data), `now` = topology/one_electrode.py.
Part 2: the patients of signal_measures_check.py: repeatable, unique, bursts."""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import signal_measures_check as M  # noqa: E402
import numpy as np  # noqa: E402

from eegtda.topology import one_electrode as E  # noqa: E402

D, FS, T, NS = M.D, M.FS, M.T, 12
KEYS = ("total", "number", "entropy")


def linear(seed):
    """[half 1, half 2] of (NS, 19, T): stationary linear Gaussian, nothing else."""
    g = np.random.default_rng([21, seed])
    n = 2 * NS * T
    f = np.fft.rfftfreq(n, 1 / FS)
    slope, mix = g.uniform(1, 3.5), np.linalg.cholesky(np.exp(-M.DIST / g.uniform(0.4, 1.6)) + 1e-6 * np.eye(19))
    p = np.maximum(f, 0.5) ** -slope
    p /= p[(f >= 0.5) & (f <= 45)].sum()
    for lo, hi in ((1.5, 8), (3, 12)):
        c, w = g.uniform(lo, hi), g.uniform(0.3, 2)
        q = 1 / (1 + ((f - c) / (w / 2)) ** 2)
        p = p + g.gamma(1, 0.5) * q / q.sum()
    amp = np.sqrt(np.where((f >= 0.5) & (f <= 45), p, 0))
    x = mix @ np.fft.irfft(np.fft.rfft(g.normal(size=(19, n)), axis=1) * amp, n, axis=1)
    x = x.reshape(19, 2 * NS, T).transpose(1, 0, 2)
    return [x[:NS], x[NS:]]


def before(halves, g):
    out = []
    for x in halves:
        z = D.standardise(x)
        lag = [D.embedding_delay(z[:, [e]]) for e in range(19)]
        one = lambda w: np.mean([E.cloud(D.distances(w[[e]], lag[e], 7, 150))[:3] for e in range(19)], axis=0)
        out.append(np.mean([one(w) - np.mean([one(D.surrogate(w, g)) for _ in range(2)], axis=0) for w in z[:6]], axis=0))
    return np.array(out)


def now(halves, g, n):
    r = E.patient_readouts({"dl_x": np.concatenate(halves), "dl_half": np.repeat([0, 1], NS)}, g, n_segments=n)
    return np.array([r[f"e1_{k}_half"] for k in KEYS]).T, np.array([r[f"e1_{k}_raw_half"] for k in KEYS]).T


def one(a):
    kind, seed, folder = a
    f = Path(folder) / f"{kind}{seed}.npz"
    if f.exists():
        return
    g = np.random.default_rng([5, seed])
    if kind == "linear":
        h = linear(seed)
        d, raw = now(h, g, 6)
        np.savez(f, now=d, raw=raw, before=before(h, g))
        return
    h, lock, _ = M.patient(seed)
    d, raw = now(h, g, 8)
    r = np.random.default_rng([11, seed])  # the first draws of M.patient
    r.uniform(size=4)
    w = r.gamma(1.0, 0.7) + r.gamma(0.8, 0.6)
    r.uniform(size=2), [r.integers(19) for _ in range(2)]
    for _ in range(2):
        r.uniform(0, 0.8, 19), r.integers(0, 2)
    bs, _, pd = r.random() < 0.2, r.uniform(), r.random() < 0.15
    np.savez(f, now=d, raw=raw, o=[np.r_[M.spatial_measures(x, FS), M.general(x)] for x in h], lock=lock, w=w, bs=bs, pd=pd)


if __name__ == "__main__":
    from multiprocessing import Pool

    from scipy.stats import spearmanr

    from eegtda.milestone1 import best_r2

    folder, jobs = sys.argv[1], int(sys.argv[2])
    os.makedirs(folder, exist_ok=True)
    todo = [("linear", i, folder) for i in range(100)] + [("mixed", i, folder) for i in range(2000, 2240)]
    with Pool(jobs) as p:
        list(p.imap_unordered(one, todo))
    q = [np.load(f"{folder}/linear{i}.npz") for i in range(100)]
    rel = lambda y: (lambda r: 2 * r / (1 + r))(np.corrcoef(y.T)[0, 1])
    print("1. 100 purely linear patients, 6 segments per half: data minus surrogates should be 0 and not repeatable")
    print(f"{'':10s}{'raw':>8s}{'before: mean':>14s}{'repeatable':>12s}{'now: mean':>12s}{'repeatable':>12s}")
    for j, k in enumerate(KEYS):
        b, n, r = (np.array([a[m] for a in q])[:, :, j] for m in ("before", "now", "raw"))
        print(f"{k:10s}{r.mean():8.2f}{b.mean():14.3f}{rel(b):12.2f}{n.mean():12.3f}{rel(n):12.2f}")
    q = [np.load(f"{folder}/mixed{i}.npz") for i in range(2000, 2240)]
    get = lambda m: np.array([a[m] for a in q], dtype=float)
    o, bs, pd, lock, w = get("o"), get("bs") > 0, get("pd") > 0, get("lock"), get("w")
    plain = ~bs & ~pd
    s = plain & (w > 1)
    print(f"2. 240 mixed patients, 8 segments per half ({plain.sum()} without bursts or discharges, {s.sum()} of them with strong rhythms)")
    print(f"{'':10s}{'repeatable':>11s}{'unique':>8s}{'repeatable, plain':>19s}{'bursts, SD':>12s}{'discharges, SD':>16s}{'wave shape':>12s}")
    for j, k in enumerate(KEYS):
        y = get("now")[:, :, j]
        r, m = np.corrcoef(y.T)[0, 1], y.mean(axis=1)
        u = 1 - np.mean([best_r2(y[:, 1], o[:, 0]), best_r2(y[:, 0], o[:, 1])]) / r
        z = lambda g: (m[g].mean() - m[plain].mean()) / m[plain].std()
        print(f"{k:10s}{rel(y):11.2f}{u:8.2f}{rel(y[plain]):19.2f}{z(bs & ~pd):12.1f}{z(pd & ~bs):16.1f}{spearmanr(m[s], lock[s])[0]:12.2f}")
