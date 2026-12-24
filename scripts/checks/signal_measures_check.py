"""Which loop measures of the signal part carry something ordinary EEG measures do not? (2026-12-24)

Made-up patients only; no real data. The numbers rank the options, they do not predict real results.
Every patient has two halves. Traits vary between patients: spectral slope, two rhythms, how the
signal spreads over the head, burst suppression (20 %), periodic discharges (15 %) and `lock`: how
tightly the second harmonic of the rhythms follows the main wave. `lock` changes the wave shape but
not the spectrum, so it is real information that band powers cannot see (the positive control).

    python scripts/checks/signal_measures_check.py run  OUT_FOLDER FIRST LAST JOBS   # makes patients
    python scripts/checks/signal_measures_check.py eval OUT_FOLDER                   # prints the table
"""

import glob
import os
import sys
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np  # noqa: E402
from scipy.signal import butter, lfilter, sosfiltfilt  # noqa: E402

from eegtda.benchmarks.signal_measures import spatial_measures  # noqa: E402
from eegtda.topology import delay as D  # noqa: E402

FS, T, NS = 128, 640, 12  # Hz, samples per 5 s segment, segments per half
USED, K_JOINT, K_ONE = 8, 4, 2  # segments used for the loops; surrogates per segment
BAND = butter(4, [4, 13], "bandpass", fs=FS, output="sos")
_p = np.random.default_rng(0).normal(size=(19, 3))
_p /= np.linalg.norm(_p, axis=1, keepdims=True)
DIST = np.linalg.norm(_p[:, None] - _p[None], axis=2)


def patient(seed):
    """[half 1, half 2] of (NS, 19, T) and the patient's `lock` (0-1)."""
    g = np.random.default_rng([11, seed])
    n = NS * T
    mix = np.linalg.cholesky(np.exp(-DIST / g.uniform(0.4, 1.6)) + 1e-6 * np.eye(19))
    a, f = g.uniform(0.80, 0.985), [g.uniform(1.5, 8), g.uniform(3, 12)]
    w, q = [g.gamma(1.0, 0.7), g.gamma(0.8, 0.6)], [g.uniform(0.95, 0.997) for _ in f]
    topo = [np.exp(-DIST[g.integers(19)] / 0.8) for _ in f]
    lag = [g.uniform(0, 0.8, 19) * g.integers(0, 2) for _ in f]
    bs, sup, pd, rate, lock = g.random() < 0.2, g.uniform(0.2, 0.45), g.random() < 0.15, g.uniform(0.7, 2), g.random()
    out = []
    for _ in range(2):
        x = mix @ lfilter([1], [1, -a], g.standard_normal((19, n + 200)), axis=1)[:, 200:]
        x /= x.std()
        for k in range(2):
            z = lfilter([1], [1, -2 * q[k] * np.cos(2 * np.pi * f[k] / FS), q[k] ** 2], g.standard_normal(n + 400) + 0j)
            z = np.fft.ifft(np.fft.fft(z[400:].real) * np.r_[1, 2 * np.ones(n // 2 - 1), 1, np.zeros(n // 2 - 1)])
            z /= z.real.std()
            h = z**2 / np.abs(z)  # second harmonic: same size, twice the phase
            free = np.roll(h, int(g.integers(3 * FS, 9 * FS)))  # same spectrum, no fixed phase relation
            h = np.sqrt(lock) * h + np.sqrt(1 - lock) * free
            for s, m in ((z, 1), (0.5 * h, 2)):
                x += w[k] * topo[k][:, None] * (s[None] * np.exp(-1j * m * lag[k][:, None])).real
        if pd:
            t = np.cumsum(g.normal(FS / rate, FS / rate * 0.08, int(n / FS * rate) + 2)).astype(int)
            s = np.zeros(n)
            s[t[t < n - 20]] = 1
            s = np.convolve(s, np.diff(np.hanning(16)), "same")
            x += 4 * s / np.abs(s).max() * topo[0][:, None]
        if bs:
            m, i = np.zeros(n), 0
            while i < n:
                on = int(g.uniform(1, 3) * FS)
                m[i : i + on] = 1
                i += on + int(on * sup / (1 - sup) * g.uniform(0.6, 1.4))
            x *= np.convolve(m, np.hanning(33) / np.hanning(33).sum(), "same") + 0.05
        x += 0.05 * g.standard_normal(x.shape)
        out.append(x.reshape(19, NS, T).transpose(1, 0, 2))
    return out, lock, g


def from_bars(b):
    """Summaries of one diagram (n, 2) in units of the median distance."""
    if len(b) < 3:
        return dict.fromkeys(NAMES, 0.0)
    x, r = b[:, 1] - b[:, 0], np.log(b[:, 1] / b[:, 0])
    p, s, mid = x / x.sum(), np.sort(x)[::-1], b.mean(axis=1)
    m = (p * mid).sum()
    ll = np.log(r) - np.log(r).mean() - np.euler_gamma  # Bobrowski and Skraba 2023, Rips
    grid = np.linspace(0, 1.5, 61)
    curve = ((b[:, :1] <= grid) & (b[:, 1:] > grid)).sum(axis=0)
    return {"total": x.sum(), "entropy": -(p * np.log(p)).sum(), "longest": s[0], "number of loops": len(x),
            "peak of Betti curve": curve.max(), "mean length": x.mean(), "entropy / log(number)": -(p * np.log(p)).sum() / np.log(len(x)),
            "variation of lengths": x.std() / x.mean(), "gap score (1st-2nd)/1st": 1 - s[1] / s[0], "landscape area": (x**2).sum() / 4,
            "scale of the loops": m, "spread of the scales": np.sqrt((p * (mid - m) ** 2).sum()),
            "longest ratio death/birth": r.max(), "significant loops": (np.exp(-np.exp(ll)) < 0.05).mean()}  # fmt: skip


NAMES = ()
NAMES = tuple(from_bars(np.array([[1, 2.0], [1, 1.5], [1, 1.7], [1, 1.2]])))


def loops(d):
    med = np.median(d[np.triu_indices(len(d), 1)])
    return list(from_bars(D.bars(d) / med).values())


def centred(seg, t, n=300):
    """Perea and Harer's normalisation: every window vector minus its mean, scaled to length 1."""
    m = seg.shape[1] - 6 * t
    x = np.stack([seg[:, i * t : i * t + m] for i in range(7)])
    x -= x.mean(axis=0, keepdims=True)
    x /= np.sqrt((x**2).sum(axis=(0, 1), keepdims=True)) + 1e-12
    return D.distances(x.reshape(-1, m), 1, 1, n)  # x is the finished cloud: one "delay"


def sublevel(x):
    """[entropy/log n, variation of lengths, skewness of midpoints] of the valleys of one signal."""
    order, parent, low, bars = np.argsort(x, kind="stable"), {}, {}, []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in map(int, order):
        parent[i], low[i] = i, x[i]
        for j in (i - 1, i + 1):
            if j in parent:
                a, b = find(i), find(j)
                if a != b:
                    if low[a] < low[b]:
                        a, b = b, a
                    if x[i] > low[a]:
                        bars.append((low[a], x[i]))
                    parent[a] = b
    b = np.array(bars)
    if len(b) < 4:
        return [0.0] * 3
    w, m = b[:, 1] - b[:, 0], b.mean(axis=1)
    p = w / w.sum()
    return [-(p * np.log(p)).sum() / np.log(len(w)), w.std() / w.mean(), ((m - m.mean()) ** 3).mean() / (m.std() ** 3 + 1e-12)]


def one(args):
    """Features of one patient: {design: (2 halves, segments, features)} for data and surrogates."""
    seed, folder = args
    f = Path(folder) / f"{seed}.npz"
    if f.exists():
        return
    halves, lock, g = patient(seed)
    out = {k: [] for k in ("joint", "joint_s", "one", "one_s", "centred", "band", "band_s", "valley", "valley_s", "ordinary")}
    for x in halves:
        z = D.standardise(x)
        t, w = D.embedding_delay(z), z[:USED]
        y = sosfiltfilt(BAND, x.transpose(1, 0, 2).reshape(19, -1), axis=1).reshape(19, -1, T).transpose(1, 0, 2)
        zb = D.standardise(y)
        tb = D.embedding_delay(zb)
        te = [D.embedding_delay(z[:, [e]]) for e in range(19)]
        s = [[D.surrogate(q, g) for _ in range(K_JOINT)] for q in w]
        joint = lambda q, t=t: loops(D.distances(q, t, 7, 300))
        each = lambda q, te=te: np.mean([loops(D.distances(q[[e]], te[e], 7, 150)) for e in range(19)], axis=0)
        valley = lambda q: np.median([sublevel(r) for r in q], axis=0)
        out["joint"].append([joint(q) for q in w])
        out["joint_s"].append([[joint(r) for r in rr] for rr in s])
        out["one"].append([each(q) for q in w[:4]])
        out["one_s"].append([[each(r) for r in rr[:K_ONE]] for rr in s[:4]])
        out["centred"].append([loops(centred(q, t)) for q in w])
        out["band"].append([joint(q, tb) for q in zb[:USED]])
        out["band_s"].append([[joint(D.surrogate(q, g), tb) for _ in range(K_ONE)] for q in zb[:USED]])
        out["valley"].append([valley(q) for q in w])
        out["valley_s"].append([[valley(r) for r in rr] for rr in s])
        out["ordinary"].append(np.r_[spatial_measures(x, FS), general(x)])
    np.savez(f, lock=lock, **{k: np.array(v, dtype=np.float32) for k, v in out.items()})


def general(s):
    """More ordinary measures: band shares, entropy, amplitude, correlation, Hjorth, kurtosis, skewness."""
    p, f = np.abs(np.fft.rfft(s * np.hanning(T), axis=2)) ** 2, np.fft.rfftfreq(T, 1 / FS)
    p, f = p[:, :, (f >= 0.5) & (f <= 45)], f[(f >= 0.5) & (f <= 45)]
    p = p / p.sum(axis=2, keepdims=True)
    o = [np.log(p[:, :, (f >= a) & (f < b)].sum(axis=2) + 1e-9).mean()
         for a, b in ((0.5, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 13), (13, 20), (20, 30), (30, 45))]  # fmt: skip
    o += [np.log(p.max(axis=2)).mean(), -(p * np.log(p + 1e-300)).sum(axis=2).mean()]
    r, d = np.log(s.std(axis=2)), np.diff(s, axis=2)
    mob = d.std(axis=2) / s.std(axis=2)
    z = (s - s.mean(axis=2, keepdims=True)) / s.std(axis=2, keepdims=True)
    a = np.abs(s).reshape(len(s), 19, -1, 64).mean(axis=3)
    o += [r.std(axis=0).mean(), mob.mean(), (np.diff(d, axis=2).std(axis=2) / d.std(axis=2) / mob).mean(),
          np.log((z**4).mean()), np.abs((z**3).mean(axis=2)).mean(), (z**3).mean(), np.mean(a < 0.25 * np.median(a))]  # fmt: skip
    return np.array(o)


def evaluate(folder):
    from joblib import Parallel, delayed
    from scipy.stats import spearmanr

    from eegtda.milestone1 import best_r2

    a = [np.load(f) for f in sorted(glob.glob(f"{folder}/*.npz"))]
    c = np.array([q["ordinary"] for q in a])
    lock, slow = np.array([float(q["lock"]) for q in a]), c.mean(axis=1)[:, 0]
    rows = []
    label = {"joint": "all 19 together", "one": "one electrode at a time", "band": "all 19, 4-13 Hz", "valley": "valleys of the signal"}
    for k, name in {**label, "centred": "all 19, centred"}.items():
        y = np.array([q[k] for q in a])
        names = NAMES if k != "valley" else ("entropy / log(number)", "variation of lengths", "skewness of midpoints")
        for j, n in enumerate(names):
            rows.append((name, n, y[..., j].mean(axis=2)))
            if k == "joint":
                rows.append((name + ", SD over segments", n, y[..., j].std(axis=2)))
            if k in label:
                s = np.array([q[k + "_s"] for q in a])[..., j].mean(axis=3)
                rows.append((name + " - surrogates", n, (y[..., j] - s).mean(axis=2)))

    def score(y):
        r = np.corrcoef(y[:, 0], y[:, 1])[0, 1]
        if not r > 0.15:
            return 2 * r / (1 + r), np.nan
        return 2 * r / (1 + r), 1 - np.mean([best_r2(y[:, 1], c[:, 0]), best_r2(y[:, 0], c[:, 1])]) / r

    res = Parallel(-1)(delayed(score)(y) for _, _, y in rows)
    print(f"{len(a)} made-up patients, {c.shape[2]} ordinary measures")
    print(f"{'design':38s}{'measure':28s}{'repeatable':>11s}{'unique':>8s}{'slow EEG':>10s}{'wave shape':>12s}")
    for (d, n, y), (rel, u) in sorted(zip(rows, res), key=lambda q: -np.nan_to_num(q[1][1], nan=-9)):
        m = y.mean(axis=1)
        print(f"{d:38s}{n:28s}{rel:11.2f}{u:8.2f}{spearmanr(m, slow)[0]:+10.2f}{spearmanr(m, lock)[0]:+12.2f}")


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
