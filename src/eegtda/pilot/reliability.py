"""Stage 7 tests 7 and 9: is each candidate readout reliable, and are there loops at all?
(outcome-blind, aggregates only)

reliability (test 7). Two independent halves of each patient's data give two values of every
candidate (topology/candidates.py keys cand_{ranking}_{null}_{agg}_{readout}):
    win     mean over the odd vs the even selected windows
    static  the readout of the first- vs the second-half sub-epoch patient-mean matrix (Stage 4
            _h1/_h2; Stage 3 halves share no samples since 2026-12-14)
Across patients r = corr(half A, half B); Spearman-Brown 2r / (1 + r) is the reliability of the
full-data readout (95 % CI from Fisher's z). Split-half reliability alone passes pure noise
whose level differs between patients (the noise level is itself reliable), so the same is
computed after regressing both halves on the patient's estimation noise, edge-profile
reliability, recorded minutes and the skewness of the edge residuals (Stage 6 nu_edge_noise_sd,
nu_edge_reliability, log nu_recorded_min; mean over windows of the skewness of the electrode-fit
residuals): what is left is reliable and not just noise or signal quality. Skewness is there because residual_perm builds its null from each vector's own values, so
its readouts could track the shape of the edge distribution rather than topology.

signal_quality (2026-12-14). Distribution of nu_edge_reliability (all pilot patients and the
non-suppressed ones; pilot/decide.py proposes decision matching_reliability_target from it) and,
per candidate, the Spearman correlation of the patient readout with nu_edge_reliability and with
bm_amplitude: how much a readout follows signal quality, before any outcome is seen.

loop_presence (test 9, data side). Share of windows (win) and of patients (static) with at least
one H1 bar above the null's 95th percentile of the longest bar. pilot/decide.py compares it with
the false-positive rate of the same candidate in null_calibration.json: loops are present if the
data rate is well above the calibrated rate.
"""

from __future__ import annotations

import math

import numpy as np

from eegtda.pilot.common import PatientInputs, mean_se, quantiles, rate
from eegtda.topology.candidates import AGGREGATIONS, CANDIDATE_RANKINGS, NULLS, READOUTS
from eegtda.topology.graph_topology import residual


def residual_skewness(inp: PatientInputs) -> float:
    """Mean over the patient's windows of the skewness of the electrode-fit residuals."""
    vals = []
    for z in inp.z:
        r = residual(np.asarray(z, dtype=float))
        sd = r.std()
        if sd > 0:
            vals.append(float(np.mean(((r - r.mean()) / sd) ** 3)))
    return float(np.mean(vals)) if vals else math.nan


def _halves(t: dict, base: str, agg: str, readout: str) -> tuple[float, float]:
    if agg == "win":
        v = t.get(f"{base}_win_{readout}_windows")
        if v is None or np.asarray(v).size < 2:
            return (math.nan, math.nan)
        v = np.asarray(v, dtype=float)
        return (float(np.nanmean(v[0::2])), float(np.nanmean(v[1::2])))
    a, b = t.get(f"{base}_static_{readout}_h1"), t.get(f"{base}_static_{readout}_h2")
    return (math.nan, math.nan) if a is None or b is None else (float(a), float(b))


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def _sb(r: float) -> float:
    """Spearman-Brown; a split-half correlation at or below 0 means no reliability (0)."""
    if not np.isfinite(r):
        return math.nan
    return 2 * r / (1 + r) if r > 0 else 0.0


def _fisher_ci(r: float, n: int) -> tuple[float, float]:
    if not np.isfinite(r) or n < 4 or abs(r) >= 1:
        return (math.nan, math.nan)
    z, se = math.atanh(r), 1 / math.sqrt(n - 3)
    return (math.tanh(z - 1.959964 * se), math.tanh(z + 1.959964 * se))


def _residualise(a: np.ndarray, b: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove the covariates' fit to the patient mean from both halves (same coefficients)."""
    design = np.column_stack([np.ones(len(a)), x])
    beta = np.linalg.lstsq(design, (a + b) / 2, rcond=None)[0]
    return a - design @ beta, b - design @ beta


def candidate_reliability(inputs) -> dict:  # noqa: ANN001 (iterable of PatientInputs)
    pats = list(inputs)
    cov = np.array(
        [
            [
                p.noise.get("nu_edge_noise_sd", np.nan),
                p.noise.get("nu_edge_reliability", np.nan),
                np.log(max(p.noise.get("nu_recorded_min", np.nan), 1e-9)),
                residual_skewness(p),
            ]
            if p.noise
            else [np.nan, np.nan, np.nan, np.nan]
            for p in pats
        ],
        dtype=float,
    ).reshape(len(pats), 4)
    if len(pats) and not np.isfinite(cov[:, 1]).any():  # Stage 6 from before nu_edge_reliability
        cov = np.delete(cov, 1, axis=1)
    out: dict = {"n_patients": len(pats), "candidates": {}}
    for tag in CANDIDATE_RANKINGS:
        for null in NULLS:
            for agg in AGGREGATIONS:
                for readout in READOUTS:
                    key = f"cand_{tag}_{null}_{agg}_{readout}"
                    h = np.array(
                        [_halves(p.topology, f"cand_{tag}_{null}", agg, readout) for p in pats],
                        dtype=float,
                    )
                    ok = np.isfinite(h).all(axis=1) if h.size else np.zeros(0, bool)
                    a, b = h[ok, 0], h[ok, 1]
                    r = _corr(a, b)
                    lo, hi = _fisher_ci(r, int(ok.sum()))
                    adj_ok = ok & np.isfinite(cov).all(axis=1)
                    if adj_ok.sum() >= 5:
                        ra, rb = _residualise(h[adj_ok, 0], h[adj_ok, 1], cov[adj_ok])
                        r_adj = _corr(ra, rb)
                    else:
                        r_adj = math.nan
                    out["candidates"][key] = {
                        "n": int(ok.sum()),
                        "split_half_r": r,
                        "reliability": _sb(r),
                        "reliability_ci": [_sb(lo), _sb(hi)],
                        "reliability_noise_adjusted": _sb(r_adj),
                        "n_noise_adjusted": int(adj_ok.sum()),
                        "between_patient_sd": float(np.std((a + b) / 2, ddof=1))
                        if a.size > 1
                        else math.nan,
                    }
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return math.nan
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    return _corr(ra, rb)


def signal_quality(inputs, suppression_max: float = 0.5) -> dict:  # noqa: ANN001
    """nu_edge_reliability distribution, and each candidate's Spearman correlation with
    nu_edge_reliability and bm_amplitude (outcome-blind, aggregates only)."""
    pats = list(inputs)
    rel = np.array([(p.noise or {}).get("nu_edge_reliability", np.nan) for p in pats], dtype=float)
    amp = np.array([(p.benchmarks or {}).get("bm_amplitude", np.nan) for p in pats], dtype=float)
    sup = np.array([(p.benchmarks or {}).get("bm_suppression", np.nan) for p in pats], dtype=float)
    non_supp = np.isfinite(sup) & (sup < suppression_max)

    def dist(v: np.ndarray) -> dict:
        v = v[np.isfinite(v)]
        if v.size == 0:
            return {"n": 0}
        q = np.quantile(v, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90])
        return {"n": int(v.size), **dict(zip(("q05", "q10", "q25", "q50", "q75", "q90"), q.tolist()))}

    out: dict = {"n_patients": len(pats), "edge_reliability": dist(rel),
                 "edge_reliability_non_suppressed": dist(rel[non_supp]), "candidates": {}}  # fmt: skip
    for tag in CANDIDATE_RANKINGS:
        for null in NULLS:
            for agg in AGGREGATIONS:
                for readout in READOUTS:
                    key = f"cand_{tag}_{null}_{agg}_{readout}"
                    v = np.array([float(p.topology[key]) if key in p.topology else np.nan
                                  for p in pats], dtype=float)  # fmt: skip
                    out["candidates"][key] = {
                        "spearman_reliability": _spearman(v, rel),
                        "spearman_amplitude": _spearman(v, amp),
                    }
    return out


def loop_presence(inputs) -> dict:  # noqa: ANN001 (iterable of PatientInputs)
    pats = list(inputs)
    out: dict = {"n_patients": len(pats), "candidates": {}}
    for tag in CANDIDATE_RANKINGS:
        for null in NULLS:
            base = f"cand_{tag}_{null}"
            win = [np.asarray(p.topology[f"{base}_win_bars_windows"], float) for p in pats
                   if f"{base}_win_bars_windows" in p.topology]  # fmt: skip
            win_all = np.concatenate(win) if win else np.array([])
            win_all = win_all[np.isfinite(win_all)]
            static = np.array([float(p.topology.get(f"{base}_static_bars", np.nan)) for p in pats])
            static = static[np.isfinite(static)]
            out["candidates"][f"{tag}_{null}"] = {
                "win": {"share_with_bar": rate(win_all > 0), "bars": mean_se(win_all)},
                "static": {"share_with_bar": rate(static > 0), "bars": mean_se(static),
                           "patients_share_of_windows_with_bar": quantiles(
                               np.array([np.mean(w[np.isfinite(w)] > 0) for w in win if np.isfinite(w).any()]))},
            }  # fmt: skip
    return out
