"""Calibration and sensitivity of the Milestone 1 balanced surrogate (2026-12-21).

Simulated patients: 19 scalp channels, 8 windows of 60 s at 128 Hz, 10 sources (AR(2) rhythms of a
given bandwidth plus 1/f noise) mixed onto the electrodes by a Gaussian spread (volume
conduction), plus sensor noise. Optionally 4 of the sources are coupled in a lagged ring
(each drives the next with a delay). Per patient: 50 sorted random sub-epochs per window
(2 s Hann, 50 % overlap), block_stats, patient_network with balanced signs, and the M1 readouts.

Reported per condition and block length: edge level (share of edges above / below the surrogates'
95th / 5th percentile per edge), readout level (share of patients with maxlog above the
surrogates' 95th percentile, and below the 5th), surrogate-as-data rate, and the mean excess.
Usage: python scripts/m1_calibration_sim.py [n_patients] [seed]
"""

from __future__ import annotations

import sys

import numpy as np

from eegtda.connectivity.dwpli import SubEpochDesign, subepoch_spectra
from eegtda.connectivity.pooled import block_stats, patient_network
from eegtda.topology.graph_topology import SCALP_XY
from eegtda.topology.m1 import score

FS, WIN_S, N_WIN, K = 128.0, 60.0, 8, 50
DESIGN = SubEpochDesign(sub_epoch_s=2.0, overlap=0.5)


def ar2(n: int, f0: float, bw: float, rng: np.random.Generator) -> np.ndarray:
    r = 1.0 - np.pi * bw / FS
    a1, a2 = 2 * r * np.cos(2 * np.pi * f0 / FS), -(r**2)
    e = rng.normal(size=n + 500)
    x = np.zeros(n + 500)
    for t in range(2, n + 500):
        x[t] = a1 * x[t - 1] + a2 * x[t - 2] + e[t]
    x = x[500:]
    return x / x.std()


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1 / FS)
    s = (rng.normal(size=f.size) + 1j * rng.normal(size=f.size)) / np.maximum(f, 0.5)
    x = np.fft.irfft(s, n)
    return x / x.std()


def patient(rng, bw: float, sigma: float, ring: float, block: int, n_surr: int) -> dict:
    n = int(FS * WIN_S * N_WIN)
    src_xy = rng.uniform(-0.8, 0.8, size=(10, 2))
    src = np.stack([ar2(n, rng.uniform(8.5, 11.5), bw, rng) + 0.5 * pink(n, rng) for _ in range(10)])
    if ring > 0:  # lagged ring on sources 0-3: each gets the previous one delayed by ~25 ms
        lag = 3
        for i in range(4):
            j = (i + 1) % 4
            src[j, lag:] += ring * src[i, :-lag]
    d2 = ((SCALP_XY[:, None, :] - src_xy[None, :, :]) ** 2).sum(-1)
    a = np.exp(-d2 / (2 * sigma**2))
    x = a @ src + 0.3 * rng.normal(size=(19, n))
    x -= x.mean(axis=0, keepdims=True)  # average reference
    stats = []
    w = int(FS * WIN_S)
    for k in range(N_WIN):
        seg = x[:, k * w:(k + 1) * w]
        used = np.sort(rng.choice(59, size=K, replace=False))
        spec = subepoch_spectra(seg, FS, (4.0, 13.0), DESIGN, used, "hann")
        stats.append(block_stats(spec, block))
    pn = patient_network(stats, n_surr, rng, {"ta": None})
    z, sv = pn["ta_z"], pn["ta_surrogates"]
    q95, q05 = np.quantile(sv, 0.95, axis=0), np.quantile(sv, 0.05, axis=0)
    sc = score(z, sv, "residual_perm", True)
    return {"edge_up": float(np.mean(z > q95)), "edge_lo": float(np.mean(z < q05)),
            "pat_up": sc["p_upper"] <= 0.05, "pat_lo": sc["p_lower"] <= 0.05,
            "loo_up": float(sc["loo_above"].mean()), "excess": sc["maxlog"],
            "mean_z": float(z.mean())}  # fmt: skip


def main(n_pat: int = 40, seed: int = 1, blocks=(6, 8, 12), n_surr: int = 100) -> list[dict]:
    conds = [("indep, alpha 0.1 Hz", 0.1, 0.05, 0.0), ("mixing 0.45, alpha 1 Hz", 1.0, 0.45, 0.0),
             ("mixing 0.45, alpha 0.2 Hz", 0.2, 0.45, 0.0), ("ring 0.6 + mixing 0.45", 1.0, 0.45, 0.6)]  # fmt: skip
    rows = []
    for name, bw, sig, ring in conds:
        for b in blocks:
            rng = np.random.default_rng([seed, b, int(bw * 100), int(ring * 10)])
            res = [patient(rng, bw, sig, ring, b, n_surr) for _ in range(n_pat)]
            row = {"condition": name, "block": b, "n": n_pat}
            for k in res[0]:
                row[k] = float(np.mean([r[k] for r in res]))
            rows.append(row)
            print(row, flush=True)
    return rows


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
