"""Toy simulation: what can a ~20 min recording support?  (window length, overlap, sub-epoch overlap)

Standalone dev tool (numpy, scipy, ripser). Run:  python scripts/sim_short_recording.py [patients_per_group]
Results and reading: docs/simulations.md

Assumptions (all stated in the report; this is a toy, not the data):
  * 171-d connectivity state = A u(t) + estimator noise; u(t) in R^2.
  * 'ring' patient: u moves around the unit circle (one revolution per T_rev min, with phase diffusion).
    'blob' patient: u is a 2-d Ornstein-Uhlenbeck process with the same covariance and a matched correlation time.
  * Estimator noise: independent per sub-epoch and per edge, variance chosen so that a 30 s window with
    K=15 sub-epochs (2 s, no overlap) has per-edge SD 0.045, the measured null SD in docs/dwpli_subepochs.md;
    a window averages the sub-epochs inside it, so variance ~ 1/K and overlapping windows share noise.
    This gives SD 0.032 at K=29 (measured 0.027), 0.058 at K=9, 0.078 at K=5, 0.023 at K=59.
  * Readout: longest H1 bar of the Rips filtration after dividing distances by their median.
  * 'nuisance': two blob groups that differ only in noise SD (x1.0 vs x1.5): a good readout should NOT separate them.
"""

from __future__ import annotations

import sys
import time
from multiprocessing import Pool

import numpy as np
from ripser import ripser
from scipy.spatial.distance import pdist, squareform

DIM = 171
DUR = 1200  # s of data
SIGMA_K15 = 0.045  # measured null SD of the band-averaged dwPLI^2, 30 s window, 2 s/0% (docs/dwpli_subepochs.md)
SUB_VAR = SIGMA_K15**2 * 15  # per-sub-epoch noise variance

# name: (window s, hop s, sub-epoch hop s)  sub hop 2 -> K=W/2 ; sub hop 1 (50% overlap) -> K=W-1
DESIGNS = {
    "30s K15 (2s/0%), no win overlap": (30, 30, 2),
    "30s K29 (2s/50%), no win overlap": (30, 30, 1),
    "10s K5 (2s/0%), no win overlap": (10, 10, 2),
    "10s K9 (2s/50%), no win overlap": (10, 10, 1),
    "60s K59 (2s/50%), no win overlap": (60, 60, 1),
    "30s K29, 50% win overlap": (30, 15, 1),
    "60s K59, 50% win overlap": (60, 30, 1),
    "60s K59, hop 10 s": (60, 10, 1),
}


def latent(rng, kind, t_rev_min):
    """u(t) on a 1 s grid, shape (DUR, 2)."""
    n = DUR
    dt = 1 / 60.0  # min per sample
    omega = 2 * np.pi / t_rev_min
    if kind == "ring":
        phase_var = 0.1 * omega  # rad^2 per min
        th = rng.uniform(0, 2 * np.pi) + np.cumsum(
            omega * dt + np.sqrt(phase_var * dt) * rng.normal(size=n)
        )
        return np.c_[np.cos(th), np.sin(th)]
    tau = t_rev_min / (2 * np.pi)
    a = np.exp(-dt / tau)
    u = np.empty((n, 2))
    u[0] = rng.normal(size=2) * np.sqrt(0.5)
    s = np.sqrt(0.5 * (1 - a * a))
    eps = rng.normal(size=(n, 2)) * s
    for i in range(1, n):
        u[i] = a * u[i - 1] + eps[i]
    return u


def make_patient(seed, kind, t_rev_min, delta, noise_mult):
    rng = np.random.default_rng(seed)
    u = latent(rng, kind, t_rev_min)
    a = delta * np.sqrt(DIM)
    q, _ = np.linalg.qr(rng.normal(size=(DIM, 2)))
    amp = a * q  # (171, 2)
    sd = np.sqrt(SUB_VAR) * noise_mult
    noise2 = rng.normal(size=(DUR // 2, DIM)) * sd  # sub-epochs every 2 s
    noise1 = rng.normal(size=(DUR - 1, DIM)) * sd  # sub-epochs every 1 s (50% overlap)
    return u, amp, noise2, noise1


def build_cloud(pat, design):
    u, amp, noise2, noise1 = pat
    w, hop, sub = design
    cu = np.vstack([np.zeros((1, 2)), np.cumsum(u, axis=0)])
    noise = noise1 if sub == 1 else noise2
    cn = np.vstack([np.zeros((1, DIM)), np.cumsum(noise, axis=0)])
    pts = []
    t0 = 0
    while t0 + w <= DUR:
        ubar = (cu[t0 + w] - cu[t0]) / w
        i0 = t0 // sub
        i1 = (t0 + w - 2) // sub  # last sub-epoch start index (inclusive)
        k = i1 - i0 + 1
        nbar = (cn[i1 + 1] - cn[i0]) / k
        pts.append(amp @ ubar + nbar)
        t0 += hop
    return np.array(pts)


def longest_h1(x):
    d = squareform(pdist(x))
    d = d / np.median(d[np.triu_indices_from(d, 1)])
    dgm = ripser(d, distance_matrix=True, maxdim=1)["dgms"][1]
    return float((dgm[:, 1] - dgm[:, 0]).max()) if len(dgm) else 0.0


def auc(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(
        ((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum())
        / (len(a) * len(b))
    )


def job(args):
    seed, kind, t_rev, delta, nm = args
    pat = make_patient(seed, kind, t_rev, delta, nm)
    return {name: longest_h1(build_cloud(pat, d)) for name, d in DESIGNS.items()}


def run(n_per_group, t_revs, deltas):
    rows = []
    with Pool(2) as pool:
        for delta in deltas:
            for t_rev in t_revs:
                base = 1000 * int(t_rev) + int(delta * 1000)
                tasks = (
                    [(base + i, "ring", t_rev, delta, 1.0) for i in range(n_per_group)]
                    + [(base + 500 + i, "blob", t_rev, delta, 1.0) for i in range(n_per_group)]
                    + [(base + 900 + i, "blob", t_rev, delta, 1.5) for i in range(n_per_group)]
                )
                res = pool.map(job, tasks)
                ring, blob, noisy = (res[i * n_per_group : (i + 1) * n_per_group] for i in range(3))
                for name in DESIGNS:
                    r, b, nz = ([x[name] for x in grp] for grp in (ring, blob, noisy))
                    rows.append((delta, t_rev, name, auc(r, b), auc(nz, b)))
    return rows


def main(n: int = 60) -> None:
    t0 = time.time()
    t_revs, deltas = (5, 20, 60), (0.015, 0.025, 0.04)
    rows = run(n, t_revs=t_revs, deltas=deltas)
    print(
        f"patients per group: {n}   elapsed {time.time() - t0:.0f} s   (AUC standard error about 0.04)"
    )
    for delta in deltas:
        print(
            f"\nper-edge signal RMS {delta}   (ring-vs-blob AUC | noise-level confound |2AUC-1|, 0 = none)"
        )
        print(f"{'design':<36}" + "".join(f"  Trev={t:>2}min" for t in t_revs))
        for name in DESIGNS:
            cells = []
            for t in t_revs:
                r = next(x for x in rows if x[0] == delta and x[1] == t and x[2] == name)
                cells.append(f"  {r[3]:.2f} | {abs(2 * r[4] - 1):.2f}")
            print(f"{name:<36}" + "".join(cells))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
