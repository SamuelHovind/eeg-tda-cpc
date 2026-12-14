"""Stage 9 analysis of one subset (pipeline v2): primary test, incremental value, curve test,
secondary readouts, sensitivity analyses; returns results.json and plot_data.json content.

Everything returned is an aggregate (no identifiers, no per-patient values), so both files can go
through the masked export. Order of the analysis:

  population   decision analysis_population (non_suppressed: bm_suppression < stats.suppression_max)
  outcome      decision outcome_coding (grouped_3: CPC 1-2 / 3 / 4-5 -> 0 / 1 / 2)
  primary      association.trend_test (Freedman-Lane, strata, two-sided)
  incremental  incremental.incremental_value (M0 covariates + comparators + signal-quality spline
               terms (stats.snr_adjusters) vs M1 + readout)
  family       Holm over the two p-values if decision aim2_mode is confirmatory; otherwise both are
               reported as exploratory and no confirmatory claim is made
  curve        association.curve_test on the candidate's excess Betti-1 curve (secondary)
  secondary    the candidate's two other readouts, Stage 5 variability (exploratory)
  sensitivity  each changes one thing and repeats the primary and incremental analyses (no tests
               of significance are claimed); a binary contrast runs only if both groups have at
               least stats.min_group_n_contrast patients. The window-mean readout over the fixed
               analysis_minutes subset instead of all usable windows. Signal quality (2026-12-14): the readout
               with reliability capped at decision matching_reliability_target (one-sided noise
               matching, nobody excluded), and permutation strata crossed with reliability tertiles
  descriptive  signal_quality: readout and outcome-group composition per quintile of edge-profile
               reliability and of amplitude; population_loss: patients outside the analysis
               population and the selected windows' suppression share, per outcome group
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from eegtda.config import Config
from eegtda.stats.association import curve_test, group_summary, trend_test
from eegtda.stats.data import GROUP_NAMES, AnalysisData, make_strata
from eegtda.stats.incremental import Reduction, incremental_value

READOUT_LABEL = {"bars": "Bars above null", "auc": "Excess area", "maxpers": "Longest bar"}
BINARY_NAMES = {"1-2_vs_3-5": ("CPC 1-2", "CPC 3-5"), "1-2_vs_4-5": ("CPC 1-2", "CPC 4-5"),
                "1-2_vs_3": ("CPC 1-2", "CPC 3")}  # fmt: skip


def reliability_strata(strata: np.ndarray, reliability: np.ndarray, min_size: int) -> np.ndarray:
    """Existing strata crossed with tertiles of edge-profile reliability (small cells pooled)."""
    cuts = np.quantile(reliability, [1 / 3, 2 / 3])
    tert = np.digitize(reliability, cuts)
    return make_strata(pd.DataFrame({"s": np.asarray(strata).astype(str), "r": tert}), min_size)


def signal_quality(data: AnalysisData, y: np.ndarray, names: tuple[str, ...]) -> dict:
    """Readout mean and outcome-group counts per quintile of each signal-quality column (aggregates)."""
    out: dict[str, Any] = {}
    for col, label in (("nu_edge_reliability", "Edge-profile reliability"),
                       ("bm_amplitude", "Amplitude (uV)")):  # fmt: skip
        src = data.nuisance if col.startswith("nu_") else data.comparators
        if col not in src:
            continue
        x = src[col].to_numpy(dtype=float)
        ok = np.isfinite(x)
        if ok.sum() < 10:
            continue
        edges = np.quantile(x[ok], np.linspace(0, 1, 6))
        b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 4)
        bins = []
        for i in range(5):
            m = ok & (b == i)
            v = data.readout[m]
            bins.append({"n": int(m.sum()), "lower": float(edges[i]), "upper": float(edges[i + 1]),
                         "mean": float(v.mean()) if v.size else None,
                         "se": float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else None,
                         "groups": _counts(y[m], names)})  # fmt: skip
        rho = pd.Series(data.readout[ok]).corr(pd.Series(x[ok]), method="spearman")
        out[col] = {"label": label, "spearman_with_readout": float(rho), "bins": bins}
    return out


def population_loss(cfg: Config, data: AnalysisData, population: str, scheme: str) -> dict:
    """Per outcome group: patients loaded, inside and outside the analysis population, and the
    selected windows' suppression share (bm_suppression) inside it."""
    used, y, names = outcome(data, scheme)
    d = data.select(used)
    inside = population_mask(cfg, d, population)
    return {
        "population": population,
        "loaded": _counts(y, names),
        "inside": _counts(y[inside], names),
        "outside": _counts(y[~inside], names),
        "suppression_share_inside": group_summary(d.suppression[inside], y[inside], names),
    }


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def outcome(data: AnalysisData, scheme: str) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """(mask of patients used, outcome 0..K-1, group names) for an outcome scheme."""
    g = data.group
    if scheme == "grouped_3":
        return np.ones(g.size, dtype=bool), g, GROUP_NAMES
    if scheme == "1-2_vs_3-5":
        return np.ones(g.size, dtype=bool), (g >= 1).astype(int), BINARY_NAMES[scheme]
    if scheme == "1-2_vs_4-5":
        m = g != 1
        return m, (g[m] == 2).astype(int), BINARY_NAMES[scheme]
    if scheme == "1-2_vs_3":
        m = g != 2
        return m, (g[m] == 1).astype(int), BINARY_NAMES[scheme]
    raise ValueError(f"unknown outcome scheme {scheme!r}")


def population_mask(cfg: Config, data: AnalysisData, population: str) -> np.ndarray:
    if population == "all":
        return np.ones(data.n, dtype=bool)
    if population == "non_suppressed":
        s = data.suppression
        return np.isfinite(s) & (s < cfg.stats.suppression_max)
    raise ValueError(f"unknown analysis_population {population!r}")


def _counts(y: np.ndarray, names: tuple[str, ...]) -> dict[str, int]:
    return {name: int((y == i).sum()) for i, name in enumerate(names)}


def _settings(cfg: Config) -> dict:
    cl = cfg.stats.classification
    return {"n_perm": int(cfg.stats.n_permutations), "n_boot": int(cfg.stats.n_bootstrap),
            "n_splits": int(cl.n_splits), "n_repeats": int(cl.n_repeats),
            "lr_method": str(cfg.stats.lr_method), "n_perm_lr": int(cfg.stats.n_permutations_lr),
            "alpha": float(cfg.stats.alpha)}  # fmt: skip


def run_pair(cfg: Config, data: AnalysisData, scheme: str, reduction: Reduction | None,
             rng: np.random.Generator, extra_covariates: list[str] | None = None) -> dict:  # fmt: skip
    """Primary trend test + incremental value for one dataset and outcome scheme."""
    s = _settings(cfg)
    used, y, names = outcome(data, scheme)
    d = data.select(used)
    z = d.covariates.to_numpy(dtype=float)
    if extra_covariates:
        z = np.hstack([z, d.nuisance[extra_covariates].to_numpy(dtype=float)])
    out: dict[str, Any] = {"scheme": scheme, "n": int(d.n), "groups": _counts(y, names)}
    out["primary"] = trend_test(d.readout, y, z, d.strata, s["n_perm"], s["n_boot"], rng)
    out["primary"]["label"] = "Trend per group step (SD units)" if len(names) > 2 \
        else f"Adjusted difference, {names[1]} - {names[0]} (SD units)"  # fmt: skip
    out["readout_by_group"] = group_summary(d.readout, y, names)
    z_inc = np.hstack([z, d.adjusters.to_numpy(dtype=float)]) if d.adjusters.shape[1] else z
    out["incremental"] = incremental_value(
        y, z_inc, d.comparators.to_numpy(dtype=float), d.readout, d.strata, rng,
        n_splits=s["n_splits"], n_repeats=s["n_repeats"], n_boot=s["n_boot"],
        lr_method=s["lr_method"], n_perm_lr=s["n_perm_lr"], reduction=reduction)  # fmt: skip
    return out


def _row(name: str, res: dict | None, note: str = "") -> dict:
    if res is None:
        return {"analysis": name, "available": False, "note": note, "n": None}
    disc = res["incremental"].get("discrimination") or {}
    return {"analysis": name, "available": True, "note": note, "n": res["n"],
            "groups": res["groups"],
            "effect": {"estimate": res["primary"]["estimate"], "ci": res["primary"]["ci"]},
            "p_trend": res["primary"]["p"], "p_incremental": res["incremental"]["p"],
            "delta_auc": disc.get("delta_auc") or {"estimate": None, "ci": [None, None]}}  # fmt: skip


def sensitivities(cfg: Config, data: AnalysisData, population: str, scheme: str,
                  reduction: Reduction | None, rng: np.random.Generator) -> list[dict]:  # fmt: skip
    """Every sensitivity analysis, run or listed as not run with the reason."""
    rows: list[dict] = []
    min_n = int(cfg.stats.min_group_n_contrast)
    main = data.select(population_mask(cfg, data, population))

    other = "all" if population == "non_suppressed" else "non_suppressed"
    d_other = data.select(population_mask(cfg, data, other))
    label = "Whole cohort (incl. suppressed)" if other == "all" else "Non-suppressed only"
    rows.append(_row(label, run_pair(cfg, d_other, scheme, reduction, rng)) if d_other.n
                else _row(label, None, "no patients"))  # fmt: skip

    for contrast, label in (("1-2_vs_4-5", "Extremes: CPC 1-2 vs 4-5"),
                            ("1-2_vs_3", "Survivors: CPC 1-2 vs 3")):  # fmt: skip
        used, y, names = outcome(main, contrast)
        counts = _counts(y, names)
        if min(counts.values()) < min_n:
            rows.append(
                _row(
                    label,
                    None,
                    f"not run: a group has fewer than {min_n} patients "
                    f"({', '.join(f'{k} {v}' for k, v in counts.items())})",
                )
            )
            continue
        rows.append(_row(label, run_pair(cfg, main, contrast, reduction, rng)))

    label = "Sedation proxy (beta power) as covariate"
    if "nu_beta_rel" in main.nuisance and np.isfinite(main.nuisance["nu_beta_rel"]).any():
        d = main.select(np.isfinite(main.nuisance["nu_beta_rel"].to_numpy(dtype=float)))
        rows.append(_row(label, run_pair(cfg, d, scheme, reduction, rng, ["nu_beta_rel"]),
                         f"{main.n - d.n} patients without the proxy left out"))  # fmt: skip
    else:
        rows.append(_row(label, None, "not available: nu_beta_rel missing (rerun Stages 3 and 6)"))

    day = main.nuisance["nu_day"].to_numpy(dtype=float) if "nu_day" in main.nuisance \
        else np.full(main.n, np.nan)  # fmt: skip
    for d_val in (1, 2):
        label = f"Day {d_val} only (all selected windows on day {d_val})"
        d = main.select(np.isclose(day, d_val))
        _, y, names = outcome(d, scheme)
        if d.n == 0 or min(_counts(y, names).values()) < 5:
            rows.append(_row(label, None, "not run: a group has fewer than 5 patients"))
        else:
            rows.append(_row(label, run_pair(cfg, d, scheme, reduction, rng)))

    target = (data.meta.get("matching") or {}).get("target_reliability") \
        if isinstance(data.meta.get("matching"), dict) else None  # fmt: skip
    label = (f"Reliability capped at {target:.2f} (noise added above it; nobody excluded)"
             if target is not None else "Reliability capped (noise matching)")  # fmt: skip
    if main.fixed is not None:
        minutes = cfg.decisions.get("analysis_minutes")
        d8 = main.with_readout(main.fixed, main.key)
        rows.append(_row(f"Window mean over the fixed {minutes} minutes (not all windows)",
                         run_pair(cfg, d8, scheme, reduction, rng) if d8.n else None,
                         "" if d8.n else "not available: rerun Stage 4 with this version"))  # fmt: skip

    dc = None if main.capped is None else main.with_readout(main.capped, main.key)
    counts = _counts(*outcome(dc, scheme)[1:]) if dc is not None and dc.n else {}
    if dc is None:
        note = data.meta.get("matching") if isinstance(data.meta.get("matching"), str) else ""
        rows.append(_row(label, None, f"not run: {note or 'no capped readouts'}"))
    elif not counts or min(counts.values()) < 5:
        rows.append(_row(label, None, "not run: no capped readouts (Stage 3 halves missing?) or a "
                                      "group with fewer than 5 patients"))  # fmt: skip
    else:
        rel = main.nuisance["nu_edge_reliability"].to_numpy(dtype=float) \
            if "nu_edge_reliability" in main.nuisance else np.full(main.n, np.nan)  # fmt: skip
        share = float(np.mean(rel > float(target))) if target is not None else float("nan")
        rows.append(_row(label, run_pair(cfg, dc, scheme, reduction, rng),
                         f"{share:.0%} of patients had noise added; "
                         f"{main.n - dc.n} without a capped value left out"))  # fmt: skip

    label = "Permutation strata x reliability tertiles"
    if "nu_edge_reliability" in main.nuisance and np.isfinite(
        main.nuisance["nu_edge_reliability"].to_numpy(dtype=float)
    ).all():
        d = main.select(np.ones(main.n, dtype=bool))
        d.strata = reliability_strata(d.strata, d.nuisance["nu_edge_reliability"].to_numpy(dtype=float),
                                      int(cfg.stats.min_stratum_size))  # fmt: skip
        rows.append(_row(label, run_pair(cfg, d, scheme, reduction, rng)))
    else:
        rows.append(_row(label, None, "not available: nu_edge_reliability missing (rerun Stage 6)"))

    from eegtda.stats.data import readouts_from

    for name, folder in (cfg.stats.alternative_runs or {}).items():
        vals = readouts_from(cfg, list(main.ids), folder)
        if not np.isfinite(vals).any():
            rows.append(_row(str(name), None, "not available: no readouts in that run's folder"))
            continue
        d = main.with_readout(vals, main.key)
        rows.append(_row(str(name), run_pair(cfg, d, scheme, reduction, rng),
                         f"{main.n - d.n} patients missing in that run"))  # fmt: skip
    if not cfg.stats.alternative_runs:
        rows.append(_row("Laplacian reference / other analysis minutes", None,
                         "not run: needs a separate Stages 1-4 run (stats.alternative_runs)"))  # fmt: skip
    rows.append(_row("Non-neurological CPC 5 excluded", None,
                     "not available: no cause-of-death column"))  # fmt: skip
    return rows


def analyse(cfg: Config, data: AnalysisData, subset: str, reduction: Reduction | None,
            seed: int) -> tuple[dict, dict]:  # fmt: skip
    """(results, plot_data) for one subset."""
    rng = np.random.default_rng(seed)
    s = _settings(cfg)
    population = str(cfg.decisions.get("analysis_population"))
    scheme = str(cfg.decisions.get("outcome_coding"))
    mode = str(cfg.decisions.get("aim2_mode"))
    readout_name = data.key.rsplit("_", 1)[1]
    label = READOUT_LABEL.get(readout_name, readout_name)
    pop = population_mask(cfg, data, population)
    main = data.select(pop)
    counts = {**data.meta, "n_loaded": int(data.n), "n_population": int(main.n),
              "n_outside_population": int(data.n - main.n)}  # fmt: skip
    used, y, names = outcome(main, scheme)
    counts["groups"] = _counts(y, names)
    res = run_pair(cfg, main, scheme, reduction, rng)

    results: dict[str, Any] = {
        "stage": 9, "subset": subset, "mode": mode, "primary_key": data.key,
        "readout": label, "outcome_coding": scheme, "population": population,
        "counts": counts,
        "covariates": list(main.covariates.columns), "comparators": list(main.comparators.columns),
        "comparator_reduction": str(cfg.decisions.get("comparator_reduction")),
        "primary": res["primary"], "readout_by_group": res["readout_by_group"],
        "incremental": res["incremental"],
    }  # fmt: skip
    pvals = {"primary": res["primary"]["p"], "incremental": res["incremental"]["p"]}
    if mode == "confirmatory":
        results["family"] = {"method": "holm", "alpha": s["alpha"], "p_adjusted": holm(pvals),
                             "rejected": {k: v <= s["alpha"] for k, v in holm(pvals).items()}}  # fmt: skip
    else:
        results["family"] = {"method": None, "note": "descriptive mode (aim2_mode): p-values are "
                             "exploratory; no confirmatory claim"}  # fmt: skip

    md = main.select(used)
    results["curve"] = curve_test(md.curves, y, md.covariates.to_numpy(dtype=float), md.strata,
                                  names, s["n_perm"], s["n_boot"], s["alpha"], rng)  # fmt: skip
    z = md.covariates.to_numpy(dtype=float)
    results["secondary"] = {
        "note": "exploratory",
        "readouts": {READOUT_LABEL.get(k, k): trend_test(v, y, z, md.strata, s["n_perm"], 0, rng)
                     for k, v in md.siblings.items() if np.isfinite(v).all()},
        "variability": {} if md.variability is None else {
            c: trend_test(md.variability[c].to_numpy(dtype=float), y, z, md.strata, s["n_perm"], 0, rng)
            for c in md.variability.columns
            if np.isfinite(md.variability[c].to_numpy(dtype=float)).all()},
    }  # fmt: skip
    scheme_label = "CPC 1-2 / 3 / 4-5" if scheme == "grouped_3" else " vs ".join(names)
    rows = [_row(f"Primary: {population.replace('_', '-')}, {scheme_label}", res)]
    rows += sensitivities(cfg, data, population, scheme, reduction, rng)
    results["sensitivities"] = rows
    md_y = y
    results["signal_quality"] = signal_quality(md, md_y, names)
    results["population_loss"] = population_loss(cfg, data, population, scheme)
    results["adjusters"] = list(main.adjusters.columns)
    return results, plot_data(results, data.grid, names, label)


def plot_data(results: dict, grid: np.ndarray, names: tuple[str, ...], label: str) -> dict:
    """The aggregate file the core outcome plots are drawn from (stats/plot_data.py)."""
    inc = results["incremental"]
    disc = inc.get("discrimination") or {}
    pd_: dict[str, Any] = {
        "analysis": results["subset"] if results["subset"] in ("discovery", "confirmation")
        else "discovery",
        "groups": list(names),
        "readout": {"key": results["primary_key"], "label": label},
        "readout_by_group": results["readout_by_group"],
        "primary": {k: results["primary"][k] for k in ("label", "estimate", "ci", "p", "n")},
        "excess_curve_by_group": {"grid": np.asarray(grid).tolist(),
                                  "groups": results["curve"]["groups"],
                                  "trend": results["curve"]["trend"]},
        "forest": [{k: r.get(k) for k in ("analysis", "n", "available", "note", "effect", "delta_auc")}
                   for r in results["sensitivities"]],
    }  # fmt: skip
    if results.get("signal_quality"):
        pd_["signal_quality"] = results["signal_quality"]
    if disc.get("models"):
        pd_["roc"] = {"positive": "CPC 3-5", "n": inc["n"], "fpr": disc["fpr"],
                      "models": {m: {"label": None, "tpr": v["tpr"], "auc": v["auc"],
                                     "auc_ci": v["auc_ci"]} for m, v in disc["models"].items()},
                      "delta_auc": disc["delta_auc"]}  # fmt: skip
        pd_["calibration"] = {"models": disc["calibration"]}
    return pd_
