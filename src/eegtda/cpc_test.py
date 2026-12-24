"""Step 2 of the study: do the measures that passed Milestone 1 relate to CPC at discharge?

Run once, after the outcome-blind part, by `python -m eegtda.study --cpc` (see study.py). Which
measures are tested was settled without outcomes, so every eligible patient can be used once and
no discovery/confirmation split is needed.

For each measure that passed (configs/m1_rules.yaml `cpc_test`), on the Milestone 1 population:
  trend      the measure across CPC 1-2 / 3 / 4-5, adjusted for sex: change per group step in SD
             units, permutation p (Freedman-Lane, permuted within sex x channel layout)
  added      does it add to the ordinary measures it was compared with in Milestone 1? Proportional
             odds model with sex and the ordinary measures (rank-normalised; principal components holding 90 % of
             their variance, computed without outcomes) and their curved prediction of the measure,
             with and without the measure: permutation
             likelihood-ratio p, odds ratio per SD, and the out-of-fold AUROC for CPC 3-5
All p-values of all measures share one Holm correction. Every other topological measure (ALL: those
that failed and the descriptive ones, Betti-0 included) is reported per CPC group, with the same trend and its
AUROC alone, each with an interval, without a p-value (2026-12-23): nothing is hidden, and nothing
that did not earn a test in Milestone 1 can change a verdict. If nothing passed, nothing is tested.
Classification (classify.py, both parts, whatever passed): does a support vector machine separate CPC 3-5
from 1-2 better with all of a part's topology (curves, landscapes, image, single numbers) added to the
ordinary measures? Reported as a gain in AUROC with its interval, no p-value.
Coupling measures are compared with the ordinary measures without triangle and 4-clique counts.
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

from eegtda.classify import compare
from eegtda.config import Config
from eegtda.milestone1 import (
    COMPARATORS,
    ORDINARY,
    _f,
    _fill,
    comparator_matrices,
    curved_prediction,
    load,
    rank_normal,
)
from eegtda.stats.association import trend_test
from eegtda.stats.data import GROUP_NAMES, GROUP_OF_CPC, make_strata
from eegtda.stats.incremental import auroc, fit_reduction, incremental_value
from eegtda.stats.report import holm
from eegtda.topology.m1 import CANDIDATES
from eegtda.topology.one_electrode import GRID, MEASURES, NAMES, key
from eegtda.utils.seeds import make_rng

COUPLING = ("longest_avg", "total_avg", "entropy_avg", "count_avg", "landscape_avg", "maxlog", "loop_nodes", "betti0")
SIGNAL = tuple(f"signal_{c}" for c in (*MEASURES, "all19_betti0"))
ALL = (*COUPLING, *SIGNAL)  # every one is reported


def _value(p: dict, name: str) -> float:
    return _f(p, key(name.replace("signal_", "", 1)) if name in SIGNAL else f"m1_ta_{name}")


def _topology(p: dict, part: str) -> np.ndarray:
    """Everything one part's loops give, each minus its surrogates, as one vector."""
    if part == "signal":
        return np.r_[[_f(p, f"e1_{c}") for c in NAMES], np.asarray(p["e1_vec"], float) - np.asarray(p["e1_vec_surr"], float)]
    return np.r_[[_f(p, f"m1_ta_{c}") for c in CANDIDATES], p["m1_ta_curve"], p["m1_ta_vec"]]


def _curves(pop: list[dict], cpc: np.ndarray, min_group: int, get: Any, grid: np.ndarray) -> dict[str, Any]:
    """Mean Betti-1 curve per CPC group (for a figure; descriptive)."""
    out: dict[str, Any] = {"grid": [float(x) for x in grid]}
    for k, g in enumerate(GROUP_NAMES):
        c = [get(p) for p, v in zip(pop, cpc) if np.isfinite(v) and GROUP_OF_CPC[int(v)] == k]
        c = [x for x in c if np.isfinite(x).all()]
        if len(c) >= min_group:
            c = np.array(c, float)
            out[g] = {"n": len(c), "mean": [float(x) for x in c.mean(axis=0)],
                      "standard_error": [float(x) for x in c.std(axis=0, ddof=1) / np.sqrt(len(c))]}  # fmt: skip
    return out


def _auroc(x: np.ndarray, y: np.ndarray, n_boot: int, rng: np.random.Generator) -> dict[str, Any]:
    """How well the measure alone separates CPC 3-5 from 1-2: the chance that a random patient with
    CPC 3-5 has the higher value. 0.5 = not at all; below 0.5 = lower with worse outcome."""
    a, b = x[y >= 1], x[y == 0]
    boot = [auroc(np.repeat([1, 0], [a.size, b.size]), np.concatenate([rng.choice(a, a.size), rng.choice(b, b.size)]))
            for _ in range(n_boot)]  # fmt: skip
    return {"estimate": auroc(y >= 1, x), "ci": [float(v) for v in np.quantile(boot, [0.025, 0.975])]}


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


def _quartiles(x: np.ndarray, y: np.ndarray, min_group: int) -> dict[str, Any]:
    """n and quartiles per CPC group; quartiles only from min_group patients (they describe a group,
    not single patients)."""
    return {g: {"n": int((y == k).sum()), **({"q25_q50_q75": [float(v) for v in np.percentile(x[y == k], [25, 50, 75])]}
                                             if (y == k).sum() >= min_group else {})}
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
    raw = comparator_matrices(pop)[0]
    whole = rank_normal(raw)
    spatial = rank_normal(_fill([np.asarray(p["dl_spatial"], float) for p in pop]))
    z_all, strata_cols = _covariates(cfg, [p["id"] for p in pop])
    c_all = np.array([cpc.get(p["id"], np.nan) for p in pop], dtype=float)
    single = np.array([_f(p, "pn_n_recordings") <= 1 for p in pop])
    share, n_perm, n_lr = float(r["comparator_variance"]), int(r["n_permutations"]), int(r["n_permutations_added"])
    res: dict[str, Any] = {}
    for name in (*measures, *others):
        # Betti-0 of the network is one of the ordinary measures already (a spanning-tree length)
        x = raw[:, COMPARATORS.index("betti0")] if name == "betti0" else np.array([_value(p, name) for p in pop])
        ok = np.isfinite(x) & np.isfinite(c_all)
        y = np.array([GROUP_OF_CPC[int(c)] for c in c_all[ok]])
        v: dict[str, Any] = {"part": "signal" if name in SIGNAL else "coupling", "n": int(ok.sum()),
                             "groups": _quartiles(x[ok], y, int(r["min_group"]))}  # fmt: skip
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
        v["auroc_alone"] = _auroc(x[ok], y, st.n_bootstrap, rng)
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
        comp = np.hstack([whole, spatial])[ok] if name in SIGNAL else whole[ok][:, ORDINARY]
        cl = st.classification
        # what the ordinary measures predict of this measure in a curved way counts as ordinary too
        guess = curved_prediction(x[ok], comp)
        z_a = np.hstack([z, (guess - guess.mean(axis=0)) / (guess.std(axis=0) + 1e-12)])
        a = incremental_value(y, z_a, comp, x[ok], strata, rng, n_splits=cl.n_splits, n_repeats=cl.n_repeats,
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
    out.update({"n_tests": len(pv), "alpha": alpha, "correction": "Holm over all tests", "results": res,
                "betti1_curves": {
                    "coupling, over the share of edges included, minus surrogates":
                        _curves(pop, c_all, int(r["min_group"]), lambda p: p["m1_ta_curve"], np.arange(1, 172) / 171),
                    "signal, one electrode, over the radius / median distance":
                        _curves(pop, c_all, int(r["min_group"]), lambda p: p["e1_vec"][: GRID.size], GRID),
                    "signal, one electrode, linear surrogates":
                        _curves(pop, c_all, int(r["min_group"]), lambda p: p["e1_vec_surr"][: GRID.size], GRID)}})  # fmt: skip
    ok = np.isfinite(c_all)
    y = np.array([GROUP_OF_CPC[int(c)] for c in c_all[ok]])
    if len(np.unique(y)) == 3 and np.bincount(y).min() >= int(r["min_group"]):
        comp, cl = np.hstack([whole, spatial])[ok], st.classification
        rng = make_rng(cfg.project.seed, "cpc_test", "ordinary")
        m = incremental_value(y, z_all[ok], comp, rng.normal(size=len(y)), np.zeros(len(y), int), rng,
                              n_splits=cl.n_splits, n_repeats=cl.n_repeats, n_boot=st.n_bootstrap,
                              reduction=fit_reduction(comp, [str(i) for i in range(comp.shape[1])], share))  # fmt: skip
        m0 = m["discrimination"]["models"]["M0"]  # the model without the (random) extra column
        out["ordinary_measures_together"] = {"n": len(y), "measures": int(comp.shape[1]), "auroc": m0["auc"], "ci": m0["auc_ci"]}
    out["classification"] = {}
    for part, comp in (("coupling", whole[:, ORDINARY]), ("signal", np.hstack([whole, spatial]))):
        top = np.array([_topology(p, part) for p in pop])
        ok = np.isfinite(top).all(axis=1) & np.isfinite(c_all)
        y = np.array([GROUP_OF_CPC[int(c)] >= 1 for c in c_all[ok]], dtype=int)
        if y.size and min(y.sum(), (1 - y).sum()) >= int(r["min_group"]):
            out["classification"][part] = {
                **compare(np.hstack([comp, z_all])[ok], top[ok], y, cfg.project.seed, n_boot=st.n_bootstrap),
                "ordinary_measures": f"{comp.shape[1]}, and sex"}  # fmt: skip
        else:
            out["classification"][part] = {"not_done": f"a group has fewer than {int(r['min_group'])} patients"}
    if not measures:
        out["note"] = "no measure passed both gates: nothing was tested against CPC one by one (effect sizes only, no p-values)"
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


def _group_table(rep: dict[str, Any]) -> list[str]:
    """Every measure per CPC group, with its AUROC alone."""
    rows = [(n, v) for n, v in rep.get("results", {}).items() if "auroc_alone" in v]
    if not rows:
        return []
    def cell(v: dict, g: str) -> str:
        q = v["groups"].get(g, {}).get("q25_q50_q75")
        return "-" if q is None else f"{q[1]:.3g} ({q[0]:.3g} to {q[2]:.3g})"

    out = ["  every measure per CPC group: median (middle half of the patients); SD per group step; AUROC alone for CPC 3-5",
           f"    {'':25s}{'':10s}" + "".join(f"{g:26s}" for g in GROUP_NAMES) + f"{'SD per step':24s}AUROC"]  # fmt: skip
    for n, v in rows:
        t, a = v["trend"], v["auroc_alone"]
        out.append(f"    {n:25s}{'tested' if 'added' in v else 'reported':10s}" + "".join(f"{cell(v, g):26s}" for g in GROUP_NAMES)
                   + f"{t['sd_per_group_step']:+.2f} ({t['ci'][0]:+.2f} to {t['ci'][1]:+.2f})  "
                   + f"{a['estimate']:.2f} ({a['ci'][0]:.2f} to {a['ci'][1]:.2f})")  # fmt: skip
    o = rep.get("ordinary_measures_together")
    if o:
        out.append(f"    for comparison, {o['measures']} ordinary measures together (and sex): AUROC {o['auroc']:.2f} "
                   f"({o['ci'][0]:.2f} to {o['ci'][1]:.2f}), in patients not used to fit it")  # fmt: skip
    k = len(rows)
    out.append(f"    AUROC 0.5 = no separation, below 0.5 = lower with worse outcome. With {k} measures the best one looks "
               "good partly by chance: only 'tested' ones carry a conclusion")  # fmt: skip
    out.append("    signal_: one electrode at a time, minus linear surrogates; _raw: without subtraction; all19_: all electrodes in one cloud")
    return out


def table(rep: dict[str, Any]) -> list[str]:
    """The result as plain text lines."""
    out = ["CPC test (CPC at discharge: 1-2 / 3 / 4-5; a positive trend = higher with worse outcome)"]
    if "note" in rep:
        out.append("  " + rep["note"])
    if "losses" in rep:
        out.append("  patients per CPC group: 1-2 / 3 / 4-5 / missing")
        out += [f"    {' / '.join(v.values())}  {k}" for k, v in rep["losses"].items()]
    out += _group_table(rep)
    if rep.get("classification"):
        out.append("  all topology of a part together, support vector machine, CPC 3-5 against 1-2: AUROC in patients not used to fit it")
        f = lambda v, k="auroc": f"{v[k]:.2f} ({v['ci'][0]:.2f} to {v['ci'][1]:.2f})"  # noqa: E731
        for part, v in rep["classification"].items():
            out.append(f"    {part:10s}" + (f"not done: {v['not_done']}" if "not_done" in v else
                       f"ordinary {f(v['ordinary'])}, topology alone {f(v['topology'])}, both {f(v['both'])}; "
                       f"gain {v['gain']['estimate']:+.3f} ({v['gain']['ci'][0]:+.3f} to {v['gain']['ci'][1]:+.3f})"))  # fmt: skip
        out.append("    look at the gain: topology alone can look good by repeating ordinary measures. A gain can also come from measuring the same thing more precisely, so read it together with `unique` in Milestone 1")
    for n, v in rep.get("results", {}).items():
        if "added" not in v and "not_tested" not in v:
            continue  # all it has is in the table above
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
