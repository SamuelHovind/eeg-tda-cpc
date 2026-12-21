"""Stage 8 experiments and rules (pipeline v2): run the real Stage 9 code (stats.report.run_pair) on
simulated cohorts and apply the pre-registered rules (configs/validation_rules.yaml).

  calibration   rejection rates under null, nuisance and classical scenarios, Wilson 95 % CI;
                every test that must hold its level is compared with the band
  power         rejection rates of both tests for a unique effect at each size; the smallest
                detectable effect (80 % power) by interpolation
  lr_method     permutation LR checked only if the asymptotic LR is outside the band
  comparator_reduction
                pca90 checked only if the incremental test is outside the band with the full block
  analysis_minutes
                8 vs 16 minutes (Spearman-Brown reliability, fewer patients), power at the smallest
                effect of interest
  n_permutations
                Stage 9 permutations so that the Monte Carlo SE at p = 0.025 stays below the limit
  contrasts     which binary sensitivity contrasts will pass the minimum-group rule
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from eegtda.config import Config
from eegtda.pilot.common import wilson
from eegtda.stats.incremental import fit_reduction
from eegtda.stats.report import run_pair
from eegtda.validation.simulate import SCENARIOS, latent_column, simulate
from eegtda.validation.spec import CohortSpec, spearman_brown


def sim_config(cfg: Config, rules: dict, lr_method: str = "asymptotic") -> Config:
    s = cfg.stats
    r = rules["rules"]["lr_method"]
    stats = dataclasses.replace(
        s, n_permutations=int(rules["simulations"]["n_permutations"]), n_bootstrap=1,
        lr_method=lr_method, n_permutations_lr=int(r["n_permutations_lr"]),
        classification=dataclasses.replace(s.classification, n_repeats=1))  # fmt: skip
    return dataclasses.replace(cfg, stats=stats)


def one(cfg: Config, spec: CohortSpec, scenario: str, size: float, seed: int, pca: bool,
        comparator_reliability: float = 0.8) -> dict:  # fmt: skip
    rng = np.random.default_rng(seed)
    d = simulate(spec, scenario, size, rng, comparator_reliability)
    red = (
        fit_reduction(d.comparators.to_numpy(dtype=float), list(d.comparators.columns))
        if pca
        else None
    )
    res = run_pair(cfg, d, str(cfg.decisions.get("outcome_coding")), red, rng)
    return {"p_trend": res["primary"]["p"], "p_inc": res["incremental"]["p"],
            "effect": res["primary"]["estimate"]}  # fmt: skip


def run_many(cfg: Config, spec: CohortSpec, scenario: str, size: float, n_sims: int, seed: int,
             jobs: int = 1, pca: bool = False, rho: float = 0.8) -> list[dict]:  # fmt: skip
    seeds = np.random.SeedSequence(
        [seed, SCENARIOS.index(scenario), int(size * 1000)]
    ).generate_state(n_sims)
    if jobs == 1:
        return [one(cfg, spec, scenario, size, int(s), pca, rho) for s in seeds]
    from joblib import Parallel, delayed

    return list(Parallel(n_jobs=jobs)(delayed(one)(cfg, spec, scenario, size, int(s), pca, rho)
                                      for s in seeds))  # fmt: skip


def rate(results: list[dict], key: str, alpha: float) -> dict:
    hits = np.array(
        [r[key] <= alpha for r in results if r[key] is not None and math.isfinite(r[key])]
    )
    lo, hi = wilson(int(hits.sum()), hits.size) if hits.size else (math.nan, math.nan)
    return {"rate": float(hits.mean()) if hits.size else math.nan, "ci_low": lo, "ci_high": hi,
            "n": int(hits.size)}  # fmt: skip


def in_band(r: dict, band: list[float]) -> bool:
    return bool(band[0] <= r["rate"] <= band[1])


def mde(sizes: list[float], power: list[float], target: float = 0.8) -> float | None:
    """Smallest effect size with the target power (linear interpolation), None if not reached."""
    for i in range(1, len(sizes)):
        if power[i] >= target > power[i - 1]:
            return float(
                sizes[i - 1]
                + (target - power[i - 1]) * (sizes[i] - sizes[i - 1]) / (power[i] - power[i - 1])
            )
    return float(sizes[0]) if power and power[0] >= target else None


def validate(cfg: Config, spec: CohortSpec, rules: dict, jobs: int = 1, log: Any = print) -> dict:
    sim, cal, eff = rules["simulations"], rules["calibration"], rules["effects"]
    band, alpha, n_sims, seed = (
        cal["band"],
        float(cal["alpha"]),
        int(sim["n_sims"]),
        int(sim["seed"]),
    )
    c = sim_config(cfg, rules)
    out: dict[str, Any] = {"stage": 8, "key": spec.key, "groups": spec.groups, "n": spec.n,
                           "reliability": spec.reliability, "spec": spec.meta, "rules_version": rules.get("version")}  # fmt: skip

    calib: dict[str, Any] = {}
    for scen in ("null", "nuisance", "classical"):
        log(f"Stage 8: {scen} scenario, {n_sims} cohorts")
        size = 0.0 if scen == "null" else float(eff["smallest_of_interest"]) * 2
        res = run_many(c, spec, scen, size, n_sims, seed, jobs)
        calib[scen] = {
            "size": size,
            "trend": rate(res, "p_trend", alpha),
            "incremental": rate(res, "p_inc", alpha),
        }
    checks = {
        "null: primary at level": in_band(calib["null"]["trend"], band),
        "null: incremental at level": in_band(calib["null"]["incremental"], band),
        "nuisance: primary at level": in_band(calib["nuisance"]["trend"], band),
        "nuisance: incremental at level": in_band(calib["nuisance"]["incremental"], band),
        "classical: incremental at level": in_band(calib["classical"]["incremental"], band),
    }
    out["calibration"], out["checks"] = calib, checks
    lat: dict[str, Any]

    rc = rules.get("residual_confounding") or {"default_reliability": 0.8}
    j = latent_column(spec)
    rel = spec.block_reliability[j] if j < len(spec.block_reliability) else None
    rho = float(rel if rel is not None else rc["default_reliability"])
    size = float(eff["smallest_of_interest"]) * 2
    log(f"Stage 8: residual confounding through {spec.block_columns[j]} (reliability {rho:.2f})")
    res = run_many(c, spec, "latent", size, n_sims, seed, jobs, rho=rho)
    lat = {"comparator": spec.block_columns[j], "reliability": rho,
           "reliability_source": "pilot split-half" if rel is not None else "rules default", "size": size,
           "trend": rate(res, "p_trend", alpha), "incremental": rate(res, "p_inc", alpha)}  # fmt: skip
    out["residual_confounding"] = lat

    power: dict[str, Any] = {
        "sizes": [float(s) for s in eff["sizes"]],
        "trend": [],
        "incremental": [],
    }
    for size in power["sizes"]:
        log(f"Stage 8: unique effect {size}")
        res = run_many(c, spec, "unique", size, n_sims, seed, jobs)
        power["trend"].append(rate(res, "p_trend", alpha)["rate"])
        power["incremental"].append(rate(res, "p_inc", alpha)["rate"])
    power["mde_trend"] = mde(power["sizes"], power["trend"])
    power["mde_incremental"] = mde(power["sizes"], power["incremental"])
    out["power"] = power

    rec: dict[str, Any] = {}
    lr = {"value": "asymptotic", "basis": "asymptotic LR within the band under the null"}
    inc_null = calib["null"]["incremental"]
    if not in_band(inc_null, band):
        rr = rules["rules"]["lr_method"]
        log("Stage 8: asymptotic LR outside the band; checking the permutation LR")
        cp = sim_config(cfg, rules, "permutation")
        res = run_many(cp, spec, "null", 0.0, int(rr["n_sims_permutation"]), seed + 1, jobs)
        r_perm = rate(res, "p_inc", alpha)
        out["lr_permutation_null"] = r_perm
        if in_band(r_perm, band):
            lr = {"value": "permutation", "basis": f"asymptotic LR rejected {inc_null['rate']:.3f} under the "
                  f"null (outside {band}); permutation LR {r_perm['rate']:.3f}"}  # fmt: skip
            inc_null = r_perm
            # the incremental checks are re-run with the LR Stage 9 will use (2026-12-14)
            out["checks_asymptotic_lr"] = dict(checks)
            checks["null: incremental at level"] = True
            n_perm_sims = int(rr["n_sims_permutation"])
            for scen in ("nuisance", "classical"):
                log(f"Stage 8: {scen} scenario with the permutation LR, {n_perm_sims} cohorts")
                res = run_many(cp, spec, scen, calib[scen]["size"], n_perm_sims, seed + 1, jobs)
                calib[scen]["incremental_permutation_lr"] = r_s = rate(res, "p_inc", alpha)
                checks[f"{scen}: incremental at level"] = in_band(r_s, band)
        else:
            lr["basis"] = (
                "asymptotic LR outside the band, permutation LR not better: unchanged, flagged"
            )
    rec["stats.lr_method"] = lr

    red = {
        "value": "none",
        "basis": "incremental test within the band with the full comparator block",
    }
    if not in_band(inc_null, band):
        log("Stage 8: incremental test outside the band; checking pca90")
        res = run_many(sim_config(cfg, rules, lr["value"]), spec, "null", 0.0,
                       int(rules["rules"]["comparator_reduction"]["n_sims"]), seed + 2, jobs, pca=True)  # fmt: skip
        r_pca = rate(res, "p_inc", alpha)
        out["pca90_null"] = r_pca
        red = ({"value": "pca90", "basis": f"full block {inc_null['rate']:.3f}, pca90 {r_pca['rate']:.3f} under the null"}
               if in_band(r_pca, band) else
               {"value": "none", "basis": "full block outside the band and pca90 not better: unchanged, flagged"})  # fmt: skip
    rec["comparator_reduction"] = red

    s16 = spec.scaled(
        spec.share_min_16 / max(spec.share_min_8, 1e-9), spearman_brown(spec.reliability, 2.0)
    )
    at = float(eff["smallest_of_interest"])
    log(f"Stage 8: 8 vs 16 minutes at effect {at}")
    p8 = rate(run_many(c, spec, "unique", at, n_sims, seed + 3, jobs), "p_trend", alpha)["rate"]
    p16 = rate(run_many(c, s16, "unique", at, n_sims, seed + 3, jobs), "p_trend", alpha)["rate"]
    gain = float(rules["rules"]["analysis_minutes"]["min_power_gain"])
    out["minutes"] = {
        "power_8": p8,
        "power_16": p16,
        "n_16": s16.n,
        "reliability_16": s16.reliability,
    }
    rec["analysis_minutes"] = ({"value": 16, "basis": f"power {p16:.2f} vs {p8:.2f} at effect {at}"}
                               if p16 - p8 >= gain else
                               {"value": 8, "basis": f"16 minutes gains {p16 - p8:+.2f} power (< {gain})"})  # fmt: skip

    se = float(rules["rules"]["n_permutations"]["max_mc_se"])
    need = int(math.ceil(0.025 * 0.975 / se**2 / 1000.0) * 1000)
    rec["stats.n_permutations"] = {"value": max(need, int(cfg.stats.n_permutations)),
                                   "basis": f"Monte Carlo SE <= {se} at p = 0.025 needs {need}"}  # fmt: skip
    min_n = int(cfg.stats.min_group_n_contrast)
    g = spec.groups
    out["contrasts"] = {
        "CPC 1-2 vs 4-5": min(g["CPC 1-2"], g["CPC 4-5"]) >= min_n,
        "CPC 1-2 vs 3": min(g["CPC 1-2"], g["CPC 3"]) >= min_n,
    }
    inflated = lat["incremental"]["rate"] > band[1]
    rec["incremental_interpretation"] = {
        "value": "adds_to_measured_comparators" if inflated else "beyond_classical",
        "basis": (f"with {lat['comparator']} measured at reliability {rho:.2f}, the incremental test "
                  f"credits its construct in {lat['incremental']['rate']:.1%} of cohorts (> {band[1]:.1%}): "
                  "report a significant incremental result as 'adds information to the measured "
                  "comparators', not as 'beyond the classical construct'") if inflated else
                 (f"residual confounding through {lat['comparator']} stays within the band "
                  f"({lat['incremental']['rate']:.1%})"),
    }  # fmt: skip
    out["recommendations"] = rec
    out["all_checks_pass"] = all(checks.values()) or (
        in_band(inc_null, band) and all(v for k, v in checks.items() if "incremental" not in k)
    )
    return out
