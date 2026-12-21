"""Stage 7 test 10: are the topology nulls calibrated on this data?  (outcome-blind, aggregates)

1. Own nulls, with surrogates as data. A Stage 3 surrogate has the recording's own noise (each
   channel's spectrum and amplitude, the electrode levels) but its coupling is destroyed. Fed into
   a candidate in place of the data, it should give a bar above the null in 5 % of windows (the
   bars readout counts H1 bars longer than the null's 95th percentile of the longest bar), and an
   excess area near 0. The share actually seen is the own null's false-positive rate on realistic
   coupling-free data, per ranking and aggregation:
     win     one surrogate vector per window
     static  the mean over the patient's windows of one surrogate per window (the patient-mean
             matrix), which keeps any noise structure shared by the windows
   Judged against Bradley's liberal criterion (2.5-7.5 % at 5 %) by pilot/decide.py.

2. The surrogate null cannot be checked the same way: a surrogate set against the other
   surrogates is calibrated by construction (they are exchangeable). Its risk is surrogates that
   are narrower than the data's noise, which makes it anti-conservative. The debiased dwPLI^2
   estimator is centred at 0 without coupling (it can go negative) and coupling only raises it,
   so coupling cannot put data edges in the surrogates' LOWER tail: the share of data edges below the
   window's surrogate 5th percentile is <= 5 % if the surrogates are as wide as the noise or wider,
   and above it if they are narrower. Reported per window and pooled.

Each own-null entry also has `excess_curve`: the mean excess Betti-1 curve of the surrogates fed in
as data (per patient the mean over its replicates, then mean, SE and n over patients), the
coupling-free reference for the data curves in excess_curves.json.

Output: results/pilot/null_calibration.json. Cost: the residual_perm rankings build a shuffle null
per vector, so they use fewer draws (configs pilot_tests.*).
"""

from __future__ import annotations

import numpy as np

from eegtda.config import Config
from eegtda.pilot.common import PatientInputs, Progress, mean_se, quantiles, rate
from eegtda.pilot.curves import curve_summary
from eegtda.topology import stage as stage4
from eegtda.topology.candidates import CANDIDATE_RANKINGS, h1_readouts
from eegtda.topology.graph_topology import perm_null, ranking_input
from eegtda.utils.seeds import make_rng

BRADLEY_LIBERAL = (0.025, 0.075)
LOWER_TAIL_Q = 0.05


def _readouts(
    v: np.ndarray, tag: str, grid: np.ndarray, n_levels: int, nulls: dict, n_perm: int, rng
) -> dict:
    ranking, distance = CANDIDATE_RANKINGS[tag]
    null = (
        perm_null(v, grid, n_levels, n_perm, rng, distance, h1_only=True)
        if ranking == "residual_perm"
        else nulls[tag]
    )
    return h1_readouts(ranking_input(v, ranking, distance), grid, null)


def patient_calibration(cfg: Config, inp: PatientInputs, rng: np.random.Generator) -> dict:
    """Per-patient replicates: {(tag, agg): {"bars": [...], "auc": [...]}} and lower-tail shares."""
    s = stage4.settings(cfg)
    grid, n_levels = s["grid"], s["n_levels"]
    surr = inp.surrogates
    out: dict = {"replicates": {}, "lower_tail": np.full(len(inp.z), np.nan)}
    if surr is None or surr.ndim != 3 or surr.shape[1] == 0 or not np.isfinite(surr).all():
        return out
    w, n_s, e = surr.shape
    si = np.arange(w) if inp.static_idx is None else inp.static_idx  # static windows
    n = int(round((1 + np.sqrt(1 + 8 * e)) / 2))
    nulls = stage4._fixed_nulls(
        n, tuple(grid), n_levels, cfg.topology.rank_null_orders, cfg.project.seed
    )
    pt = cfg.pilot_tests
    for tag, (ranking, _) in CANDIDATE_RANKINGS.items():
        perm = ranking == "residual_perm"
        k_win = min(
            n_s, pt.calibration_perm_draws_per_window if perm else pt.calibration_draws_per_window
        )
        k_static = pt.calibration_static_perm_draws if perm else pt.calibration_static_draws
        for agg, vectors in (
            ("win", [surr[i, j] for i in range(w) for j in rng.choice(n_s, k_win, replace=False)]),
            (
                "static",
                [surr[si, rng.integers(0, n_s, si.size)].mean(axis=0) for _ in range(k_static)],
            ),
        ):
            vals = [
                _readouts(v, tag, grid, n_levels, nulls, cfg.topology.perm_null_orders, rng)
                for v in vectors
            ]
            out["replicates"][(tag, agg)] = {
                "bars": np.array([float(r["bars"]) for r in vals]),
                "auc": np.array([float(r["auc"]) for r in vals]),
                "excess": np.mean([np.asarray(r["excess"], dtype=float) for r in vals], axis=0),
            }
    q = np.quantile(surr.reshape(w, -1), LOWER_TAIL_Q, axis=1)
    out["lower_tail"] = (inp.z < q[:, None]).mean(axis=1)
    return out


def calibration_report(cfg: Config, inputs) -> dict:  # noqa: ANN001 (iterable of PatientInputs)
    reps: dict = {}
    lower: list[np.ndarray] = []
    n_patients = n_without = 0
    inputs = list(inputs)
    prog = Progress("null calibration", len(inputs))
    for i, inp in enumerate(inputs):
        n_patients += 1
        res = patient_calibration(cfg, inp, make_rng(cfg.project.seed, "stage7", "calibration", i))
        prog.step(i)
        if not res["replicates"]:
            n_without += 1
            continue
        lower.append(res["lower_tail"])
        for key, r in res["replicates"].items():
            d = reps.setdefault(key, {"bars": [], "auc": [], "excess": []})
            d["bars"].append(r["bars"])
            d["auc"].append(r["auc"])
            d["excess"].append(r["excess"])
    own = {}
    for (tag, agg), d in sorted(reps.items()):
        bars, auc = np.concatenate(d["bars"]), np.concatenate(d["auc"])
        fpr = rate(bars > 0)
        own[f"{tag}_{agg}"] = {
            "false_positive_rate": fpr,
            "within_bradley_liberal": bool(BRADLEY_LIBERAL[0] <= fpr["rate"] <= BRADLEY_LIBERAL[1]),
            "auc_excess": mean_se(auc),
            "excess_curve": curve_summary(d["excess"]),  # per patient mean, then over patients
        }
    lt = np.concatenate(lower) if lower else np.array([])
    return {
        "n_patients": n_patients,
        "n_without_surrogates": n_without,
        "nominal": 0.05,
        "bradley_liberal": list(BRADLEY_LIBERAL),
        "own_null_with_surrogates_as_data": own,
        "surrogate_lower_tail": {
            "expected_at_most": LOWER_TAIL_Q,
            "share_of_data_edges_per_window": quantiles(lt),
            "pooled": float(np.nanmean(lt)) if lt.size else float("nan"),
            "share_of_windows_above_2x": float(np.mean(lt > 2 * LOWER_TAIL_Q))
            if lt.size
            else float("nan"),
        },
    }
