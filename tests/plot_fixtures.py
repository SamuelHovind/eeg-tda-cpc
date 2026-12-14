"""Synthetic inputs for the plot tests: a Stage 9 plot-data dict built from simulated patients
(coherent quantiles, curves, ROC and calibration), and a pilot report with excess curves."""

from __future__ import annotations

import numpy as np

from eegtda.stats.plot_data import GROUPS


def _roc(y: np.ndarray, s: np.ndarray, fpr: np.ndarray) -> np.ndarray:
    neg, pos = np.sort(s[y == 0]), s[y == 1]
    tpr = []
    for f in fpr:
        thr = np.inf if f <= 0 else neg[int(np.ceil((1 - f) * neg.size)) - 1] if f < 1 else -np.inf
        tpr.append(float(np.mean(pos > thr)))
    return np.array(tpr)


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = s[y == 1], s[y == 0]
    return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


def synthetic_plot_data(seed: int = 0, n: int = 255, effect: float = 0.3) -> dict:
    rng = np.random.default_rng(seed)
    grp = rng.choice(3, size=n, p=[0.40, 0.12, 0.48])
    readout = rng.poisson(0.6 + effect * grp, size=n).astype(float)
    grid = np.linspace(0, 1, 101)
    shape = np.exp(-(((grid - 0.22) / 0.08) ** 2))
    curves = (0.15 + 0.12 * grp[:, None]) * shape[None, :] + rng.normal(
        0, 0.25, (n, grid.size)
    ) * shape
    out: dict = {"analysis": "discovery", "groups": list(GROUPS),
                 "readout": {"key": "cand_residperm_own_static_bars", "label": "Bars above null"}}  # fmt: skip
    out["readout_by_group"] = {}
    curve_groups = {}
    for g, name in enumerate(GROUPS):
        r, c = readout[grp == g], curves[grp == g]
        q = np.quantile(r, [0.05, 0.25, 0.5, 0.75, 0.95])
        out["readout_by_group"][name] = {
            "n": int(r.size), **dict(zip(("q05", "q25", "q50", "q75", "q95"), q.tolist())),
            "mean": float(r.mean()), "se": float(r.std(ddof=1) / np.sqrt(r.size))}  # fmt: skip
        m, se = c.mean(axis=0), c.std(axis=0, ddof=1) / np.sqrt(len(c))
        curve_groups[name] = {"n": int(len(c)), "mean": m.tolist(),
                              "lo": (m - 1.96 * se).tolist(), "hi": (m + 1.96 * se).tolist()}  # fmt: skip
    z = (readout - readout.mean()) / readout.std()
    slope = float(np.polyfit(grp, z, 1)[0])
    out["primary"] = {"label": "Trend per group step (SD units)", "estimate": slope,
                      "ci": [slope - 0.12, slope + 0.12], "p": 0.004, "n": n}  # fmt: skip
    beta = np.array([np.polyfit(grp, curves[:, j], 1)[0] for j in range(grid.size)])
    half = 0.05 * shape + 0.01
    out["excess_curve_by_group"] = {
        "grid": grid.tolist(), "groups": curve_groups,
        "trend": {"label": "Trend per group step", "estimate": beta.tolist(),
                  "lo": (beta - half).tolist(), "hi": (beta + half).tolist(),
                  "significant": ((beta - half) > 0).tolist()}}  # fmt: skip
    y = (grp > 0).astype(int)
    s0 = rng.normal(0, 1, n) + 1.2 * y
    s1 = s0 + 0.6 * z + rng.normal(0, 0.2, n)
    fpr = np.linspace(0, 1, 101)
    models, cal = {}, {}
    for name, s in (("M0", s0), ("M1", s1)):
        auc = _auc(y, s)
        models[name] = {
            "tpr": _roc(y, s, fpr).tolist(),
            "auc": auc,
            "auc_ci": [auc - 0.05, auc + 0.05],
        }
        p = 1 / (1 + np.exp(-(s - np.median(s)) * 1.3))
        edges = np.quantile(p, np.linspace(0, 1, 11))
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 9)
        bins = [{"n": int((idx == b).sum()), "predicted": float(p[idx == b].mean()),
                 "observed": float(y[idx == b].mean())} for b in range(10)]  # fmt: skip
        cal[name] = {"bins": bins, "slope": 0.95 if name == "M0" else 0.9, "intercept": 0.02}
    d_auc = models["M1"]["auc"] - models["M0"]["auc"]
    out["roc"] = {"positive": "CPC 3-5", "n": n, "fpr": fpr.tolist(), "models": models,
                  "delta_auc": {"estimate": d_auc, "ci": [d_auc - 0.03, d_auc + 0.03]}}  # fmt: skip
    out["calibration"] = {"models": cal}
    rows = [("Primary: non-suppressed, CPC 1-2 / 3 / 4-5", n, slope, d_auc),
            ("Whole cohort", n + 20, slope * 0.9, d_auc * 0.9),
            ("Survivors: CPC 1-2 vs 3", 133, slope * 0.6, d_auc * 0.5),
            ("Extremes: CPC 1-2 vs 4-5", 225, slope * 1.2, d_auc * 1.1),
            ("Sedation proxy as covariate", n, slope * 0.95, d_auc),
            ("Day 1 only", 180, slope * 0.8, d_auc * 0.7),
            ("Day 2 only", 170, slope * 1.05, d_auc * 1.1)]  # fmt: skip
    out["forest"] = [{"analysis": a, "n": k, "available": True, "note": "",
                      "effect": {"estimate": e, "ci": [e - 0.15, e + 0.15]},
                      "delta_auc": {"estimate": da, "ci": [da - 0.035, da + 0.035]}}
                     for a, k, e, da in rows]  # fmt: skip
    out["forest"].append({"analysis": "Non-neurological CPC 5 excluded", "n": None,
                          "available": False, "note": "not available: no cause-of-death column"})  # fmt: skip
    # signal quality: reliability rises with better outcome, the readout follows it a little
    rel = np.clip(0.9 - 0.15 * grp + rng.normal(0, 0.08, n), 0, 1)
    amp = np.exp(np.log(12) - 0.35 * grp + rng.normal(0, 0.3, n))
    out["signal_quality"] = {}
    for col, label, x in (("nu_edge_reliability", "Edge-profile reliability", rel),
                          ("bm_amplitude", "Amplitude (uV)", amp)):  # fmt: skip
        edges = np.quantile(x, np.linspace(0, 1, 6))
        b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 4)
        bins = []
        for i in range(5):
            m = b == i
            bins.append({"n": int(m.sum()), "lower": float(edges[i]), "upper": float(edges[i + 1]),
                         "mean": float(readout[m].mean()),
                         "se": float(readout[m].std(ddof=1) / np.sqrt(m.sum())),
                         "groups": {name: int((grp[m] == g).sum()) for g, name in enumerate(GROUPS)}})  # fmt: skip
        out["signal_quality"][col] = {"label": label, "spearman_with_readout": 0.2, "bins": bins}
    return out


def synthetic_excess_section(seed: int = 0, n: int = 40) -> tuple[dict, dict]:
    """(excess_curves report section, own-null excess_curve per tag_agg) for a pilot report."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(0, 1, 101)
    shape = np.exp(-(((grid - 0.25) / 0.09) ** 2))
    cands, ref = {}, {}
    for tag in ("raw", "noderes", "noderes_dist", "residperm", "residperm_dist"):
        for null in ("own", "surr"):
            for agg in ("win", "static"):
                lvl = {"raw": -1.2, "noderes": -0.3}.get(tag.replace("_dist", ""), 0.4)
                m = lvl * shape + rng.normal(0, 0.02, grid.size) * shape
                cands[f"{tag}_{null}_{agg}"] = {
                    "mean": m.tolist(),
                    "se": (0.08 * shape).tolist(),
                    "n": n,
                }
        for agg in ("win", "static"):
            m = rng.normal(0, 0.02, grid.size) * shape
            ref[f"{tag}_{agg}"] = {"mean": m.tolist(), "se": (0.06 * shape).tolist(), "n": n}
    return {"grid": grid.tolist(), "n_patients": n, "candidates": cands}, ref
