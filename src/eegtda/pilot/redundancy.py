"""Stage 7 tests 8 and 8b: how much of each candidate is already in other measures?
(outcome-blind, aggregates only)

A readout tau = t + e (true score + estimation noise) can only be predicted through t, so its
cross-validated R^2 from any comparator set X is at most its reliability. What topology could add
beyond X is the reliable variance X does not explain:

    unique = reliability - R^2_cv(tau | X)        (R^2 floored at 0)

If it is near 0, an incremental-value test of the readout over X has no power by construction.
Comparator sets, each fitted by ridge regression with 10-fold cross-validation (penalty chosen by
leave-one-out inside each training fold):

  classical  Stage 6 bm_*: amplitude, suppression, relative band powers, spectral entropy, mean
             dwPLI^2, clustering, log path length, efficiency (patient means)
  clique     test 8b. By Euler-Poincare on the clique complex,
                 beta1 = beta0 - 19 + E - T + K4 - K5 + ... + beta2 - beta3 + ...
             and E is fixed at each density of a rank filtration, so the Betti-1 curve is fixed by
             the clique counts and Betti-0 except for higher holes. Features, on the candidate's own
             ranking (per window then averaged, or on the patient-mean vector for static):
             triangle and 4-clique counts at 8 densities (0.05-0.40) and the area under the
             Betti-0 curve (the minimum spanning tree's filtration values). In a toy check these
             predicted 94 % of the variance of the Betti-1 area across network types but not the
             longest bar (docs/pipeline.md).
  regional   mean raw coupling within and between five scalp regions (15 values): a topographic
             comparator, since a loop on 19 electrodes is a ring of coupling around a weaker region
  all        the three together
"""

from __future__ import annotations

import numpy as np

from eegtda.pilot.common import PatientInputs
from eegtda.topology.candidates import AGGREGATIONS, CANDIDATE_RANKINGS, NULLS, READOUTS
from eegtda.topology.graph_topology import edge_filtration, ranking_input

DENSITIES = np.linspace(0.05, 0.40, 8)
REGIONS = {
    "frontal": ("Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"),
    "central": ("C3", "Cz", "C4"),
    "temporal": ("T7", "T8", "P7", "P8"),
    "parietal": ("P3", "Pz", "P4"),
    "occipital": ("O1", "O2"),
}
CHANNELS = "Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2".split()
N = 19
IU = np.triu_indices(N, 1)
LAMBDAS = np.logspace(-3, 3, 13)


def clique_features(ranked: np.ndarray) -> np.ndarray:
    """Triangle and 4-clique counts at DENSITIES, and the Betti-0 area, of one ranked vector."""
    f = edge_filtration(np.asarray(ranked, dtype=float), "norm")
    order = np.argsort(f, kind="stable")
    tri, k4 = [], []
    for d in DENSITIES:
        e = order[: int(round(d * f.size))]
        a = np.zeros((N, N), dtype=bool)
        a[IU[0][e], IU[1][e]] = True
        a |= a.T
        ai = a.astype(np.int64)
        tri.append(np.trace(ai @ ai @ ai) / 6.0)
        n4 = 0.0
        for i, j in zip(IU[0][e], IU[1][e]):
            c = np.flatnonzero(a[i] & a[j])
            if c.size > 1:
                n4 += a[np.ix_(c, c)].sum() / 2.0
        k4.append(n4 / 6.0)
    parent = list(range(N))  # Kruskal: Betti-0 area = sum of the spanning tree's filtration values

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    b0 = 0.0
    for k in order:
        ri, rj = find(int(IU[0][k])), find(int(IU[1][k]))
        if ri != rj:
            parent[ri] = rj
            b0 += float(f[k])
    return np.array([*tri, *k4, b0])


def regional_features(z: np.ndarray) -> np.ndarray:
    """Mean coupling within and between the five regions (raw values)."""
    m = np.zeros((N, N))
    m[IU] = z
    m = m + m.T
    idx = {r: [CHANNELS.index(c) for c in chs] for r, chs in REGIONS.items()}
    names = list(REGIONS)
    out = []
    for a in range(len(names)):
        for b in range(a, len(names)):
            ia, ib = idx[names[a]], idx[names[b]]
            block = m[np.ix_(ia, ib)]
            out.append(block[np.triu_indices(len(ia), 1)].mean() if a == b else block.mean())
    return np.array(out)


def _ridge_loo_lambda(x: np.ndarray, y: np.ndarray) -> float:
    """Penalty with the smallest closed-form leave-one-out error (x standardised, y centred)."""
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    best, best_err = LAMBDAS[0], np.inf
    uty = u.T @ y
    for lam in LAMBDAS:
        d = s**2 / (s**2 + lam)
        fit = u @ (d * uty)
        # 1 / n: the mean was fitted too. Without it a penalty near 0 looked perfect when there were
        # about as many features as patients (fixed 2026-12-22)
        h = (u**2 * d).sum(axis=1) + 1.0 / len(y)
        err = np.mean(((y - fit) / np.clip(1 - h, 1e-6, None)) ** 2)
        if err < best_err:
            best, best_err = lam, err
    return float(best)


def cv_r2(y: np.ndarray, x: np.ndarray, folds: int = 10, seed: int = 0) -> float:
    """Out-of-fold R^2 of a ridge fit (features standardised on each training fold)."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    ok = np.isfinite(y) & np.isfinite(x).all(axis=1)
    y, x = y[ok], x[ok]
    n = y.size
    if n < 2 * folds or x.shape[1] == 0 or y.std() == 0:
        return float("nan")
    idx = np.random.default_rng(seed).permutation(n)
    pred = np.empty(n)
    for k in range(folds):
        te = idx[k::folds]
        tr = np.setdiff1d(idx, te)
        mu, sd = x[tr].mean(axis=0), x[tr].std(axis=0)
        keep = sd > 1e-9 * (1.0 + np.abs(mu))  # a constant column has a tiny SD from rounding
        if not keep.any():
            pred[te] = y[tr].mean()
            continue
        xt = (x[tr][:, keep] - mu[keep]) / sd[keep]
        xe = (x[te][:, keep] - mu[keep]) / sd[keep]
        ym = y[tr].mean()
        lam = _ridge_loo_lambda(xt, y[tr] - ym)
        beta = np.linalg.solve(xt.T @ xt + lam * np.eye(xt.shape[1]), xt.T @ (y[tr] - ym))
        pred[te] = ym + xe @ beta
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def _value(t: dict, key: str) -> float:
    v = t.get(key)
    return float(np.asarray(v)) if v is not None and np.asarray(v).size == 1 else float("nan")


def redundancy_report(inputs, reliability: dict) -> dict:  # noqa: ANN001 (iterable of PatientInputs)
    pats: list[PatientInputs] = list(inputs)
    bm_names = sorted({k for p in pats if p.benchmarks for k in p.benchmarks})
    classical = np.array(
        [[(p.benchmarks or {}).get(k, np.nan) for k in bm_names] for p in pats], float
    )
    classical = classical.reshape(len(pats), len(bm_names))
    regional = np.array([regional_features(p.z.mean(axis=0)) for p in pats]).reshape(len(pats), -1)
    clique: dict[tuple[str, str], np.ndarray] = {}
    for tag, (ranking, distance) in CANDIDATE_RANKINGS.items():
        win = [
            np.mean([clique_features(ranking_input(w, ranking, distance)) for w in p.z], axis=0)
            for p in pats
        ]
        static = [clique_features(ranking_input(p.z_static.mean(axis=0), ranking, distance))
                  for p in pats]  # fmt: skip
        clique[(tag, "win")] = np.array(win).reshape(len(pats), -1)
        clique[(tag, "static")] = np.array(static).reshape(len(pats), -1)
    rel = reliability.get("candidates", {})
    out: dict = {"n_patients": len(pats), "classical_features": bm_names, "candidates": {}}
    for tag in CANDIDATE_RANKINGS:
        for null in NULLS:
            for agg in AGGREGATIONS:
                for readout in READOUTS:
                    key = f"cand_{tag}_{null}_{agg}_{readout}"
                    y = np.array([_value(p.topology, key) for p in pats])
                    sets = {
                        "classical": classical,
                        "clique": clique[(tag, agg)],
                        "regional": regional,
                    }
                    sets["all"] = np.hstack(list(sets.values()))
                    r2 = {name: cv_r2(y, x) for name, x in sets.items()}
                    reliab = (rel.get(key) or {}).get("reliability")
                    entry: dict[str, float | int | None] = {
                        "n": int(np.isfinite(y).sum()),
                        **{f"r2_{k}": v for k, v in r2.items()},
                    }
                    if reliab is not None and np.isfinite(reliab):
                        for name, v in r2.items():
                            entry[f"unique_vs_{name}"] = (
                                float(reliab - max(v, 0.0)) if np.isfinite(v) else None
                            )
                    out["candidates"][key] = entry
    return out
