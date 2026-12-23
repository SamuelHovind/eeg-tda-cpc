"""Step 2 of the study: do the measures that passed Milestone 1 relate to CPC at discharge?

Run once, after the outcome-blind part, by `python -m eegtda.study --cpc` (see study.py). Which
measures are tested was settled without outcomes, so every eligible patient can be used once and
no discovery/confirmation split is needed.

For each measure that passed (configs/m1_rules.yaml `cpc_test`), on the Milestone 1 population:
  trend      the measure across CPC 1-2 / 3 / 4-5, adjusted for sex: change per group step in SD
             units, permutation p (Freedman-Lane, permuted within sex x channel layout)
  added      does it add to the ordinary measures it was compared with in Milestone 1? Proportional
             odds model with sex and the ordinary measures (rank-normalised; principal components holding 90 % of
             their variance, computed without outcomes), with and without the measure: permutation
             likelihood-ratio p, odds ratio per SD, and the out-of-fold AUROC for CPC 3-5
All p-values of all measures share one Holm correction. Every other topological measure (ALL: those
that failed, the total-persistence benchmark and the descriptive ones) is reported with the same trend
as an effect size with an interval, without a p-value (2026-12-23): nothing is hidden, and nothing
that did not earn a test in Milestone 1 can change a verdict. If nothing passed, nothing is tested.
Sensitivity (descriptive, no p): CPC 1-2 against 4-5; only patients whose minutes come from one
recording. `losses` counts, per CPC group, who left the analysis at each step.

CPC is known at discharge and care may have been withdrawn partly because of the EEG, sedation is
not recorded, and only sex is available as a covariate: an association is not evidence of
prognostic value.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from eegtda.config import Config
from eegtda.milestone1 import _f, _fill, comparator_matrices, load, rank_normal
from eegtda.stats.association import trend_test
from eegtda.stats.data import GROUP_NAMES, GROUP_OF_CPC, make_strata
from eegtda.stats.incremental import fit_reduction, incremental_value
from eegtda.stats.report import holm
from eegtda.utils.seeds import make_rng

ALL = ("longest_avg", "count_avg", "total", "maxlog", "loop_nodes", "loops")  # every one is reported
SIGNAL = "loops"  # the signal part's measure; every other name is a coupling candidate


def _value(p: dict, name: str) -> float:
    return _f(p, "dl_loops" if name == SIGNAL else f"m1_ta_{name}")


def _covariates(cfg: Config, ids: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    """(sex dummies, strata columns) in the order of ids."""
    from eegtda.cohort.metadata import index_recordings, load_patients

    sex = load_patients(cfg).set_index("patient_id")["sex"].reindex(ids)
    sex = sex.astype("object").where(sex.notna(), "missing").astype(str).to_numpy()
    rec = index_recordings(cfg)
    rec = rec[rec["analysed"]].sort_values(["patient_id", "file_order"])
    layout = rec.groupby("patient_id")["layout_id"].first().reindex(ids).astype(str).to_numpy()
    z = pd.get_dummies(pd.Series(sex), drop_first=True, dtype=float).to_numpy()
    return z, pd.DataFrame({"sex": sex, "layout_id": layout})


def _quartiles(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    return {g: {"n": int((y == k).sum()), "q25_q50_q75": [float(v) for v in np.percentile(x[y == k], [25, 50, 75])]}
            for k, g in enumerate(GROUP_NAMES) if (y == k).any()}  # fmt: skip


def run(cfg: Config, rules: dict, measures: list[str], exploratory: list[str]) -> dict[str, Any]:
    """The whole analysis; returns aggregates only."""
    from eegtda.cohort.metadata import load_outcomes
    from eegtda.cohort.reporting import CPC_GROUPS, cpc_group, mask_row
    from eegtda.cohort.split import load_patient_ids

    r, st = rules["cpc_test"], cfg.stats
    out: dict[str, Any] = {"measures": list(measures), "exploratory_measures": list(exploratory)}
    ids = load_patient_ids(cfg, "all")
    ps = load(cfg, ids)
    pop = [p for p in ps if _f(p, "pn_suppression") < float(rules["population_suppression_max"])]
    cpc = load_outcomes(cfg).set_index("patient_id")["cpc"]
    steps = {"eligible (full recording on the analysis days)": ids, "enough usable minutes": [p["id"] for p in ps],
             "not suppressed (analysed)": [p["id"] for p in pop]}  # fmt: skip
    out["losses"] = {k: mask_row({g: int(sum(cpc_group(cpc.get(i, np.nan)) == g for i in v)) for g in CPC_GROUPS})
                     for k, v in steps.items()}  # fmt: skip
    others = [n for n in ALL if n not in measures]  # effect size only, whatever Milestone 1 said
    # outcome-blind preparation on the whole population
    whole = rank_normal(comparator_matrices(pop)[0])
    spatial = rank_normal(_fill([np.asarray(p["dl_spatial"], float) for p in pop]))
    z_all, strata_cols = _covariates(cfg, [p["id"] for p in pop])
    c_all = np.array([cpc.get(p["id"], np.nan) for p in pop], dtype=float)
    single = np.array([_f(p, "pn_n_recordings") <= 1 for p in pop])
    share, n_perm, n_lr = float(r["comparator_variance"]), int(r["n_permutations"]), int(r["n_permutations_added"])
    res: dict[str, Any] = {}
    for name in (*measures, *others):
        x = np.array([_value(p, name) for p in pop])
        ok = np.isfinite(x) & np.isfinite(c_all)
        y = np.array([GROUP_OF_CPC[int(c)] for c in c_all[ok]])
        v: dict[str, Any] = {"part": "signal" if name == SIGNAL else "coupling", "n": int(ok.sum()),
                             "groups": _quartiles(x[ok], y)}  # fmt: skip
        res[name] = v
        if len(np.unique(y)) < 3 or np.bincount(y).min() < int(r["min_group"]):
            v["not_tested"] = f"a CPC group has fewer than {int(r['min_group'])} patients"
            continue
        if np.ptp(x[ok]) == 0:
            v["not_tested"] = "the same value in every patient"
            continue
        rng = make_rng(cfg.project.seed, "cpc_test", name)
        z, strata = z_all[ok], make_strata(strata_cols[ok].reset_index(drop=True), st.min_stratum_size)
        t = trend_test(x[ok], y, z, strata, n_perm, st.n_bootstrap, rng)
        v["trend"] = {"sd_per_group_step": t["estimate"], "ci": t["ci"], "p": t["p"]}
        v["sensitivity"] = {}
        for label, m in (("CPC 1-2 against 4-5", y != 1), ("one recording only", single[ok])):
            yy = np.unique(y[m], return_inverse=True)[1]  # 0/2 -> 0/1
            if m.sum() and len(np.unique(yy)) > 1 and np.bincount(yy).min() >= int(r["min_group"]):
                s = trend_test(x[ok][m], yy, z[m], strata[m], 1, st.n_bootstrap, rng)
                v["sensitivity"][label] = {"n": int(m.sum()), "sd_per_group_step": s["estimate"], "ci": s["ci"]}
        if name in others:
            v["role"] = "effect size only: " + ("reliable, but did not pass" if name in exploratory else
                                                "did not pass, or never judged")  # fmt: skip
            del v["trend"]["p"]
            continue
        v["role"] = "tested"
        comp = np.hstack([whole, spatial])[ok] if name == SIGNAL else whole[ok]
        cl = st.classification
        a = incremental_value(y, z, comp, x[ok], strata, rng, n_splits=cl.n_splits, n_repeats=cl.n_repeats,
                              n_boot=st.n_bootstrap, lr_method="permutation", n_perm_lr=n_lr,
                              reduction=fit_reduction(comp, [str(i) for i in range(comp.shape[1])], share))  # fmt: skip
        d = a["discrimination"]
        v["added"] = {"p": a["p"], "odds_ratio_per_sd": a["odds_ratio_per_sd"], "fit_ok": a["fit_ok"],
                      "ordinary_measures": int(comp.shape[1]), "ordinary_components": a["comparator_columns"],
                      "auroc_ordinary": d["models"]["M0"]["auc"], "auroc_ordinary_ci": d["models"]["M0"]["auc_ci"],
                      "auroc_with_measure": d["models"]["M1"]["auc"], "auroc_gain": d["delta_auc"]}  # fmt: skip
    pv = {f"{n}:{k}": res[n][k]["p"] for n in measures for k in ("trend", "added") if k in res[n]}
    adj, alpha = holm(pv), float(st.alpha)
    for n in measures:
        for k in ("trend", "added"):
            if k in res[n]:
                p = adj[f"{n}:{k}"]
                res[n][k].update(p_holm=p, significant=bool(p <= alpha))
    out.update({"n_tests": len(pv), "alpha": alpha, "correction": "Holm over all tests", "results": res})
    if not measures:
        out["note"] = "no measure passed both gates: nothing was tested against CPC (effect sizes only, no p-values)"
    return out


def verdict(v: dict[str, Any]) -> str:
    if "not_tested" in v:
        return "not tested: " + v["not_tested"]
    if "added" not in v:
        return v["role"]
    t, a = v["trend"]["significant"], v["added"]["significant"]
    return {(True, True): "related to CPC, and adds to ordinary measures",
            (True, False): "related to CPC, but adds nothing shown beyond ordinary measures",
            (False, True): "adds to ordinary measures, but no trend on its own",
            (False, False): "no relation to CPC shown"}[(t, a)]  # fmt: skip


def table(rep: dict[str, Any]) -> list[str]:
    """The result as plain text lines."""
    out = ["CPC test (CPC at discharge: 1-2 / 3 / 4-5; a positive trend = higher with worse outcome)"]
    if "note" in rep:
        out.append("  " + rep["note"])
    if "losses" in rep:
        out.append("  patients per CPC group: 1-2 / 3 / 4-5 / missing")
        out += [f"    {' / '.join(v.values())}  {k}" for k, v in rep["losses"].items()]
    for n, v in rep.get("results", {}).items():
        out.append(f"  {n} ({v['part']}, n = {v['n']}): {verdict(v)}")
        num = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
        if "trend" in v:
            t = v["trend"]
            p = f", p = {t['p_holm']:.4f} (Holm)" if "p_holm" in t else ""
            out.append(f"    trend per group step {num(t['sd_per_group_step'])} SD "
                       f"({num(t['ci'][0])} to {num(t['ci'][1])}){p}")  # fmt: skip
        if "added" in v:
            a = v["added"]
            g = a["auroc_gain"]
            out.append(f"    added to {a['ordinary_measures']} ordinary measures: p = {a['p_holm']:.4f} (Holm); "
                       f"AUROC {num(a['auroc_ordinary'])} -> {num(a['auroc_with_measure'])}, gain "
                       f"{num(g['estimate'])} ({num(g['ci'][0])} to {num(g['ci'][1])})")  # fmt: skip
    return out
