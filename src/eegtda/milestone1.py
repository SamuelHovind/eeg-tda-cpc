"""Milestone 1: outcome-blind gates on the pooled patient network (version 2, 2026-12-22).

Are Betti-1 readouts of real post-arrest EEG reliable, and do they carry information that classical
measures do not? Reads Stage 3's pn_* arrays, Stage 4's m1_* readouts and the Stage 2 window
tables; never reads outcomes. Run on the pilot, then on the replication set (every eligible patient
not in the pilot) with the same rules.

  python -m eegtda.milestone1 --config CFG --subset pilot|replication|all [--out DIR]

Gates (configs/m1_rules.yaml; set on principle, never tuned on test data or simulations):
  measurable   per patient: share of edges above the surrogates' per-edge 95th percentile (u) and
               below their 5th (l); a patient is flagged upper (lower) when u (l) exceeds the 95th
               threshold of the same share for surrogates scored against the others. Gate: share
               flagged upper minus share flagged lower >= min_excess. Tests coupling, not topology.
  calibrated   edge level, data below the surrogates' 5th percentile (pooled), at most
               max_lower_tail. A high value means the surrogates do not fit the data, e.g. because
               the direction of the lag flips between the pooled minutes.
  reliable     Spearman-Brown corrected correlation of the readout between the first and second
               half of the windows, across patients, >= min_reliability.
  unique       judged only for a reliable readout. Comparators from one half predict the readout in
               the other half (ridge, 10-fold cross-validated, both directions averaged, R^2 floored
               at 0): unique = 1 - R^2 / r_half >= min_unique, with r_half the split-half
               correlation, the most that anything could explain. Comparators and readout share no
               data, so shared estimation noise cannot pass for redundancy. Noise in the comparators
               makes this slightly generous, so the same share with everything from the whole
               recording (`unique_same_data`, too strict) is reported beside it.
Comparators (STRUCTURE, benchmarks/signal_measures.SIGNAL_MEASURES, NUISANCE), broad on purpose:
"unique" only means "not predicted by this list", so it is fixed before the real pilot. Network:
mean dwPLI^2, triangles, 4-cliques, Betti-0, clustering, modularity, efficiency, Fiedler value,
weight and electrode-strength statistics, number of lagged source pairs and their dominance (one
lagged pair makes a chordless 4-cycle). Signal: amplitude, band powers, slope, entropies, kurtosis,
variability over time, waveform sharpness. Nuisance: suppression, recorded minutes, window span.
With about 35 comparators and fewer than about 200 patients the ridge R^2 is too low and `unique`
too high; read the replication run, and `unique_same_data`, before calling anything new.
Each candidate (topology/m1.CANDIDATES) is judged on its own; total persistence is a benchmark that
should come out more redundant than the candidates.
Also reported: theta against alpha, minutes (how many patients would be left at 6-20 minutes) and
`profile`, the aggregates needed to make simulations look like the real EEG.
Every count of 1-4 is masked in the written report (pilot/export.mask).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata

from eegtda.benchmarks.graph_measures import (
    clustering_coefficient,
    fiedler_value,
    global_efficiency,
    modularity,
    weight_statistics,
    weights,
)
from eegtda.benchmarks.signal_measures import SIGNAL_MEASURES
from eegtda.cohort.split import load_patient_ids
from eegtda.config import Config
from eegtda.connectivity.pooled import choose_windows, pair_dominance
from eegtda.paths import Paths
from eegtda.pilot.export import mask
from eegtda.pilot.redundancy import DENSITIES, clique_features, cv_r2
from eegtda.topology.graph_topology import SCALP_XY, flag_complex, residual
from eegtda.topology.m1 import BENCHMARK, CANDIDATES, thresholds
from eegtda.utils.logging import get_logger
from eegtda.utils.outcome_guard import outcome_blind

log = get_logger(__name__)
NEEDED = ("pn_ta_z", "pn_ta_signed", "pn_span_min", "pn_signal", "pn_pair_count")  # Stage 3 since 2026-12-22
STRUCTURE = ("mean_dwpli", "triangles", "four_cliques", "betti0", "clustering", "modularity",
             "efficiency", "fiedler", "weight_cv", "weight_skew", "strength_cv", "strength_skew",
             "strength_min", "share_nonpositive", "pair_dominance", "pair_count")  # fmt: skip
NUISANCE = ("suppression", "log_recorded_min", "span_min")
COMPARATORS = (*STRUCTURE, *SIGNAL_MEASURES, *NUISANCE)
MINUTES = (6, 8, 10, 12, 14, 16, 20)


def load(cfg: Config, ids: list[str]) -> list[dict[str, Any]]:
    paths, out, stale = Paths.from_config(cfg), [], 0
    for pid in ids:
        c, t = paths.connectivity(pid), paths.topology(pid)
        if not (c.exists() and t.exists()):
            continue
        with np.load(c) as a, np.load(t) as b:
            if "pn_ta_z" not in a.files:
                continue
            if any(k not in a.files for k in NEEDED) or f"m1_ta_{CANDIDATES[0]}" not in b.files:
                stale += 1
                continue
            d = {k: a[k] for k in a.files if k.startswith("pn_")}
            d.update({k: b[k] for k in b.files if k.startswith("m1_")})
        d["id"] = pid
        out.append(d)
    if stale:
        log.warning("%d patient(s) have Stage 3 or 4 output of an older version: rerun Stages 3 and 4", stale)
    return out


def _share(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.mean(x)) if x.size else float("nan")


def _f(p: dict, key: str) -> float:
    return float(p.get(key, np.nan))


def _log(x: float) -> float:
    return float(np.log(x)) if x > 0 else float("nan")


def edge_tails(p: dict, band: str = "ta") -> dict[str, float]:
    z, s = np.asarray(p[f"pn_{band}_z"], float), np.asarray(p[f"pn_{band}_surrogates"], float)
    hi, low = thresholds(s)
    u, lo = float(np.mean(z > hi)), float(np.mean(z < low))
    n = s.shape[0]
    uu, ll = np.empty(n), np.empty(n)
    for j in range(n):  # surrogate j scored against the others
        h, w = thresholds(np.delete(s, j, axis=0))
        uu[j], ll[j] = np.mean(s[j] > h), np.mean(s[j] < w)
    return {"u": u, "l": lo, "flag_up": u > thresholds(uu)[0], "flag_lo": lo > thresholds(ll)[0]}


def sb(r: float) -> float:
    return 2 * r / (1 + r) if np.isfinite(r) and r > -1 else float("nan")


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1])  # ties get their mean rank


def reliability(h: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Split-half reliability of (n, 2) half readouts, with a patient-bootstrap 95 % interval."""
    h = h[np.isfinite(h).all(axis=1)]
    out = {"n": int(len(h)), "split_half_r": float("nan"), "reliability": float("nan"),
           "reliability_ci": [float("nan")] * 2}  # fmt: skip
    if len(h) < 5 or (np.std(h, axis=0) == 0).any():
        return out
    r = float(np.corrcoef(h.T)[0, 1])
    idx = np.random.default_rng(seed).integers(0, len(h), (n_boot, len(h)))
    x = h[idx] - h[idx].mean(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = (x[..., 0] * x[..., 1]).sum(1) / np.sqrt((x[..., 0] ** 2).sum(1) * (x[..., 1] ** 2).sum(1))
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    return {**out, "split_half_r": r, "reliability": sb(r), "reliability_ci": [sb(float(lo)), sb(float(hi))]}


def structure(z: np.ndarray, signed: np.ndarray, count: float) -> list[float]:
    """The STRUCTURE comparators of one network. Clique counts and Betti-0 on the readouts' own
    ranking (they fix most of the Betti-1 curve, Euler identity); the graph measures on raw dwPLI^2."""
    f, g, w = clique_features(residual(z, True)), DENSITIES.size, weights(z)
    m = float(w.sum() / (len(w) * (len(w) - 1)))
    dom = pair_dominance(signed) if count >= 1 else 0.0  # noise when no pair is above the null
    return [float(np.mean(z)), float(f[:g].mean()), float(f[g : 2 * g].mean()), float(f[-1]),
            clustering_coefficient(w), modularity(w), global_efficiency(w) / m if m > 0 else 0.0,
            fiedler_value(w), *weight_statistics(z), dom, float(count)]  # fmt: skip


def comparator_matrices(ps: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Whole-recording (n, F) and per-half (2, n, F) comparators; missing values -> column median."""
    nui = [[_f(p, "pn_suppression"), _log(_f(p, "pn_recorded_min")), _f(p, "pn_span_min")] for p in ps]
    whole = [[*structure(np.asarray(p["pn_ta_z"], float), p["pn_ta_signed"], _f(p, "pn_pair_count")),
              *p["pn_signal"], *n] for p, n in zip(ps, nui)]  # fmt: skip
    halves = [[[*structure(np.asarray(p["pn_ta_halves"][i], float), p["pn_ta_signed_halves"][i],
                           float(p["pn_pair_count_halves"][i])), *p["pn_signal_halves"][i], *n]
               for p, n in zip(ps, nui)] for i in range(2)]  # fmt: skip

    def fill(x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        ok = np.isfinite(x)
        med = np.array([np.median(c[k]) if k.any() else 0.0 for c, k in zip(x.T, ok.T)])
        return np.where(ok, x, med)

    return fill(whole), np.stack([fill(h) for h in halves])


def uniqueness(y: np.ndarray, h: np.ndarray, whole: np.ndarray, halves: np.ndarray, rel: dict) -> dict[str, float]:
    cross = [max(0.0, v) for v in (cv_r2(h[:, 1], halves[0]), cv_r2(h[:, 0], halves[1])) if np.isfinite(v)]
    same = cv_r2(y, whole)
    r, rr = rel["split_half_r"], rel["reliability"]
    out = {"r2_cross_half": float(np.mean(cross)) if len(cross) == 2 else float("nan"),
           "r2_same_data": max(0.0, same) if np.isfinite(same) else float("nan")}  # fmt: skip
    out["unique"] = 1 - out["r2_cross_half"] / r if r > 0 else float("nan")
    out["unique_same_data"] = 1 - out["r2_same_data"] / rr if rr > 0 else float("nan")
    return out


def minutes_table(cfg: Config, ids: list[str]) -> dict[str, Any]:
    """How many patients could give N usable minutes, and how close together (outcome-blind)."""
    paths, band = Paths.from_config(cfg), next(iter(cfg.connectivity.bands_hz))
    tabs = [pd.read_parquet(paths.windows(i)) for i in ids if paths.windows(i).exists()]
    out: dict[str, Any] = {"n_patients": len(tabs)}
    for m in MINUTES:
        info = [i for pos, i in (choose_windows(t, band, int(round(m * 60 / _window_s(t)))) for t in tabs) if pos.size]
        one = [i["span_min"] for i in info if i["n_recordings"] == 1]
        out[f"{m}_min"] = {"n": len(info), "n_one_recording": len(one),
                           "median_span_min": float(np.median(one)) if one else float("nan")}  # fmt: skip
    return out


def _window_s(t: pd.DataFrame) -> float:
    p = t[t["scale"] == "primary"]
    return float((p["stop_s"] - p["start_s"]).median()) if len(p) else 60.0


def longest_minutes(tab: dict[str, Any], base: int, keep: float) -> int:
    """The longest N in `tab` that keeps at least `keep` of the patients who have `base` minutes."""
    n0 = tab[f"{base}_min"]["n"]
    ok = [m for m in MINUTES if m >= base and n0 and tab[f"{m}_min"]["n"] >= keep * n0]
    return max(ok) if ok else base


def profile(ps: list[dict], whole: np.ndarray) -> dict[str, Any]:
    """Aggregates to make simulations resemble the real EEG: 10th, 50th and 90th percentile over
    patients (at least 20 patients), never a single patient's value."""
    if len(ps) < 20:
        return {"note": "fewer than 20 patients: not written"}
    q = lambda v: [float(x) for x in np.nanpercentile(np.asarray(v, float), [10, 50, 90])]  # noqa: E731
    e = flag_complex(19).edges
    d = np.linalg.norm(SCALP_XY[e[:, 0]] - SCALP_XY[e[:, 1]], axis=1)
    near = np.searchsorted(np.quantile(d, [0.25, 0.5, 0.75]), d, side="right")
    z = np.stack([np.asarray(p["pn_ta_z"], float) for p in ps])
    noise = np.array([np.asarray(p["pn_ta_surrogates"], float).std(axis=0).mean() for p in ps])
    win = np.array([np.mean(p["pn_ta_windows"]) for p in ps])
    top = np.sort(np.clip(z, 0, None), axis=1)[:, ::-1]
    out: dict[str, Any] = {
        "percentiles": [10, 50, 90],
        "recorded_min": q([_f(p, "pn_recorded_min") for p in ps]),
        "usable_min": q([_f(p, "pn_usable_min") for p in ps]),
        "span_min": q([_f(p, "pn_span_min") for p in ps]),
        "amplitude_uv": q([_f(p, "pn_amplitude") for p in ps]),
        "suppression": q([_f(p, "pn_suppression") for p in ps]),
        "edges_above_null": q([edge_tails(p)["u"] for p in ps]),
        "edge_noise_sd": q(noise),
        "edge_spread_over_noise": q(z.std(axis=1) / noise),
        "strongest_10pct_share": q(top[:, :17].sum(1) / np.maximum(top.sum(1), 1e-12)),
        "one_minute_mean_dwpli": q(win),
        # near 1: the lag direction holds over the pooled minutes; well below 1: it changes
        "pooled_over_one_minute": q((z.mean(axis=1) / win)[win > 2 * np.median(noise)]) if (win > 2 * np.median(noise)).sum() >= 20 else None,
        "dwpli_by_distance_quartile": [q(z[:, near == k].mean(axis=1)) for k in range(4)],
        "loops_of_4_electrodes": _share([_f(p, "m1_ta_loop_nodes") == 4 for p in ps]),
        **{name: q(whole[:, k]) for k, name in enumerate(COMPARATORS[: -len(NUISANCE)])},
    }  # fmt: skip
    if len({np.asarray(p["pn_freqs"]).size for p in ps}) == 1:
        out["spectrum"] = {"hz": [float(v) for v in ps[0]["pn_freqs"]],
                           "median_relative_power": [float(v) for v in np.median([p["pn_power_by_freq"] for p in ps], axis=0)],
                           "median_dwpli": [float(v) for v in np.median([p["pn_z_by_freq"] for p in ps], axis=0)]}  # fmt: skip
    return out


def analyse(ps: list[dict], rules: dict) -> dict[str, Any]:
    g = rules["gates"]
    pop = [p for p in ps if _f(p, "pn_suppression") < float(rules["population_suppression_max"])]
    rep: dict[str, Any] = {"n": len(ps), "n_population": len(pop), "n_suppressed_out": len(ps) - len(pop),
                           "n_mixed_days": int(sum(_f(p, "pn_mixed_days") > 0 for p in ps)),
                           "n_several_recordings": int(sum(_f(p, "pn_n_recordings") > 1 for p in ps))}  # fmt: skip
    tails = [edge_tails(p) for p in pop]
    up, lo = _share([t["flag_up"] for t in tails]), _share([t["flag_lo"] for t in tails])
    lower_tail = _share([t["l"] for t in tails])
    rep["measurable"] = {"share_flag_upper": up, "share_flag_lower": lo, "excess": up - lo,
                         "pass": bool(up - lo >= g["min_excess"])}  # fmt: skip
    rep["calibrated"] = {"edge_lower_tail": lower_tail, "pass": bool(lower_tail <= g["max_lower_tail"])}
    for band in ("theta", "alpha"):
        bt = [edge_tails(p, band) for p in pop if f"pn_{band}_z" in p]
        if bt:
            rep[f"measurable_{band}"] = {"excess": _share([t["flag_up"] for t in bt]) - _share([t["flag_lo"] for t in bt]),
                                         "n": len(bt)}  # fmt: skip
    if not pop:
        return {**rep, "readouts": {}, "passing": []}
    whole, halves = comparator_matrices(pop)
    rel_edge = [sb(float(np.corrcoef(p["pn_ta_halves"])[0, 1])) for p in pop]
    names, res = COMPARATORS, {}
    for c in (*CANDIDATES, BENCHMARK, "maxlog"):
        y = np.array([_f(p, f"m1_ta_{c}") for p in pop])
        h = np.array([np.asarray(p[f"m1_ta_{c}_half"], float) for p in pop])
        rel = reliability(h)
        v: dict[str, Any] = {
            "role": "candidate" if c in CANDIDATES else "benchmark" if c == BENCHMARK else "descriptive",
            "mean": float(np.nanmean(y)), "sd": float(np.nanstd(y)),
            "share_above_null": _share([_f(p, f"m1_ta_{c}_p_upper") <= 0.05 for p in pop]),
            "share_below_null": _share([_f(p, f"m1_ta_{c}_p_lower") <= 0.05 for p in pop]),
            **rel, **uniqueness(y, h, whole, halves, rel),
            "rho_comparators": {k: spearman(y, whole[:, i]) for i, k in enumerate(names)},
            "rho_edge_reliability": spearman(y, rel_edge),
            "rho_theta_alpha": spearman(*[[_f(p, f"m1_{b}_{c}") for p in pop] for b in ("theta", "alpha")]),
        }  # fmt: skip
        if c in CANDIDATES:
            ok = bool(rel["reliability"] >= g["min_reliability"])
            v["gates"] = {"reliable": ok, "unique": bool(v["unique"] >= g["min_unique"]) if ok else "not assessed"}
            v["pass"] = bool(rep["measurable"]["pass"] and rep["calibrated"]["pass"] and v["gates"]["unique"] is True)
        res[c] = v
    rep["readouts"] = res
    rep["candidates_correlation"] = spearman(*[[_f(p, f"m1_ta_{c}") for p in pop] for c in CANDIDATES])
    rep["passing"] = [c for c in CANDIDATES if res[c]["pass"]]
    rep["profile"] = profile(pop, whole)
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eegtda.milestone1")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--rules", default=None, help="default: configs/m1_rules.yaml next to the config")
    ap.add_argument("--subset", default="pilot", choices=["pilot", "replication", "all"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    with outcome_blind():
        return _report(a)


def _report(a: argparse.Namespace) -> int:
    cfg = Config.load(a.config, allow_proposed=True)
    rules_f = Path(a.rules) if a.rules else Path(a.config).parent / "m1_rules.yaml"
    rules = yaml.safe_load(rules_f.read_text(encoding="utf-8"))
    if a.subset == "replication":
        pilot = set(load_patient_ids(cfg, "pilot"))
        ids = [i for i in load_patient_ids(cfg, "all") if i not in pilot]
    else:
        ids = load_patient_ids(cfg, a.subset)
    ps = load(cfg, ids)
    log.info("Milestone 1 on %d of %d %s patients with a pooled network", len(ps), len(ids), a.subset)
    tab, mr = minutes_table(cfg, ids), rules["minutes"]
    best = longest_minutes(tab, int(mr["base"]), float(mr["keep_share"]))
    rep = mask({"subset": a.subset, "rules_version": rules.get("version"), "n_listed": len(ids),
                "analysis_minutes": float(cfg.decisions.get("analysis_minutes")),
                "minutes": tab, "longest_minutes_by_rule": f"{best} min", **analyse(ps, rules)})  # fmt: skip
    out = Path(a.out) if a.out else Paths.from_config(cfg).results / "milestone1"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"m1_report_{a.subset}.json"
    f.write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    m, cal, yn = rep["measurable"], rep["calibrated"], lambda b: "pass" if b else "FAIL"
    print(f"Milestone 1, {a.subset}: {rep['n_population']} patients in the population")
    print(f"  measurable: excess {m['excess']:+.2f} -> {yn(m['pass'])}; "
          f"calibrated: edge lower tail {cal['edge_lower_tail']:.3f} -> {yn(cal['pass'])}")  # fmt: skip
    print(f"  {'readout':12s} {'reliability (95 % CI)':24s} {'unique':>7s} {'(same data)':>12s} {'above null':>11s} {'theta-alpha':>12s}")
    for c, v in rep["readouts"].items():
        ci = v["reliability_ci"]
        verdict = ("PASS" if v["pass"] else "fail") if "pass" in v else v["role"]
        print(f"  {c:12s} {v['reliability']:5.2f} ({ci[0]:.2f} to {ci[1]:.2f}){'':6s} {v['unique']:7.2f} "
              f"{v['unique_same_data']:12.2f} {v['share_above_null']:11.0%} {v['rho_theta_alpha']:12.2f}  -> {verdict}")  # fmt: skip
    print("  patients left by usable minutes: " + ", ".join(f"{k} min {tab_n}" for k, tab_n in
          ((k, rep["minutes"][f"{k}_min"]["n"]) for k in MINUTES)))  # fmt: skip
    print(f"  longest that keeps {mr['keep_share']:.0%} of the patients with {mr['base']} min: {best} min")
    print(f"report: {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
