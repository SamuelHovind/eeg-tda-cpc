"""The CPC test: do the loop measures that passed Milestone 1 add to the ordinary measures?

Run once, after the outcome-blind part (study.py --cpc). CPC at discharge in three groups: 1-2 / 3 / 4-5
(1-2 / 3-5 if fewer than min_group patients with the measure have CPC 3).

  added      the only test with a p-value. Proportional-odds model with sex, electrode layout, ALL ordinary
             measures of that part (ranks) and their curved prediction of the measure, without and with the
             measure (stats/incremental.py). The main measure of a part gives its verdict. The other four
             are exploratory: p-values as they are, and corrected among themselves (Westfall-Young: the
             same permutations for all four, each compared with the largest likelihood ratio of the four).
  beside the main measure   the same with the noise of the ordinary measures taken out; with the building
             blocks of the loops added (coupling); with the mostly suppressed patients included; in patients
             with little suppression (signal); and with fewer ordinary measures, without those that describe
             the pattern or wave shape themselves. These say how to read the verdict; they do not change it.
  trend      change per CPC group step in SD units with sex and layout in the model, and the AUROC alone,
             with intervals, for every measure. A trend does not answer the study question.

CPC is known at discharge and care may have been withdrawn partly because of the EEG; sedation is not
recorded; only sex can be adjusted for. An association is not evidence of prognostic value.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from eegtda.cohort.reporting import hide_groups, shares
from eegtda.config import Config
from eegtda.milestone1 import (
    AGAINST_SURROGATES,
    BLOCKS,
    COMPARED,
    FEWER,
    LITTLE_SUPPRESSION,
    MAIN,
    MEASURES,
    _f,
    _fill,
    curved_prediction,
    load,
    loop_groups,
    ordinary,
    ordinary_names,
    part_of,
    population,
    rank_normal,
    values,
)
from eegtda.stats.association import make_strata, max_lr, trend
from eegtda.stats.incremental import added_value, auroc, interval, noise_corrected, resample
from eegtda.topology.graph_topology import N_EDGES
from eegtda.topology.one_electrode import GRID
from eegtda.utils.seeds import make_rng


def groups_of(cpc: np.ndarray, min_group: int) -> tuple[np.ndarray, tuple[str, ...]]:
    """(0, 1(, 2) per patient, group names)."""
    y = np.searchsorted([2.5, 3.5], cpc)
    if 0 < (y == 1).sum() < min_group or not (y == 1).any():
        return (y >= 1).astype(int), ("CPC 1-2", "CPC 3-5")
    return y, ("CPC 1-2", "CPC 3", "CPC 4-5")


def covariates(cfg: Config, ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(columns for sex and electrode layout, permutation strata: sex x layout) in the order of ids.
    Layouts of fewer than two strata's worth of patients are taken together."""
    from eegtda.cohort.metadata import index_recordings, load_patients

    sex = load_patients(cfg).set_index("patient_id")["sex"].reindex(ids)
    sex = sex.astype("object").where(sex.notna(), "missing").astype(str).to_numpy()
    rec = index_recordings(cfg)
    rec = rec[rec["analysed"]].sort_values(["patient_id", "file_order"])
    layout = rec.groupby("patient_id")["layout_id"].first().reindex(ids).astype(str)
    small = cfg.stats.min_stratum_size
    common = layout.where(layout.map(layout.value_counts()) >= 2 * small, "other").to_numpy()
    z = np.hstack([pd.get_dummies(pd.Series(v), drop_first=True, dtype=float).to_numpy() for v in (sex, common)])
    return z, make_strata(pd.DataFrame({"sex": sex, "layout": layout.to_numpy()}), small)


def describe(x: np.ndarray, y: np.ndarray, z: np.ndarray, names: tuple[str, ...], shown: dict[str, Any], min_group: int,
             n_boot: int, rng: np.random.Generator) -> dict[str, Any]:  # fmt: skip
    """Quartiles per group, trend and AUROC alone, with intervals. shown: group sizes as they may be reported."""
    n = np.bincount(y, minlength=len(names))
    out: dict[str, Any] = {"groups": {g: {"n": shown[g], **(
        {"q25_q50_q75": [float(v) for v in np.percentile(x[y == k], [25, 50, 75])]} if n[k] >= min_group else {})}
        for k, g in enumerate(names)}}  # fmt: skip
    if n.min() < min_group or np.ptp(x) == 0:
        return {**out, "not_shown": "the same value in every patient" if n.min() >= min_group else
                f"a CPC group has fewer than {min_group} patients"}  # fmt: skip
    est, ci = trend(x, y, z, n_boot, rng)
    bad = y >= 1
    boot = np.array([auroc(bad[i], x[i]) for i in (resample(bad, rng) for _ in range(n_boot))])
    return {**out, "sd_per_group_step": est, "sd_per_group_step_ci": ci, "auroc_alone": auroc(bad, x), "auroc_alone_ci": interval(boot)}


def curves(pop: list[dict], y: np.ndarray, names: tuple[str, ...], key: str, grid: np.ndarray, min_group: int) -> dict:
    """Mean Betti-1 curve per CPC group, for a figure."""
    out: dict[str, Any] = {"grid": [float(v) for v in grid]}
    c = np.array([np.asarray(p[key], float) for p in pop])
    for k, g in enumerate(names):
        v = c[(y == k) & np.isfinite(c).all(axis=1)]
        if len(v) >= min_group:
            out[g] = {"mean": v.mean(axis=0).tolist(), "standard_error": (v.std(axis=0, ddof=1) / np.sqrt(len(v))).tolist()}
    return out


def run(cfg: Config, rules: dict, goes_on: list[str]) -> dict[str, Any]:
    """The whole analysis; returns aggregates only."""
    from eegtda.cohort.metadata import eligible_ids, load_outcomes

    r, st, seed = rules["cpc_test"], cfg.stats, cfg.project.seed
    mg = int(r["min_group"])
    cpc = load_outcomes(cfg).set_index("patient_id")["cpc"]
    ps = load(cfg, eligible_ids(cfg))
    pop = population(ps, rules)
    known = [p for p in pop if np.isfinite(cpc.get(p["id"], np.nan))]
    level = np.array([cpc[p["id"]] for p in known], float)
    z, _ = covariates(cfg, [p["id"] for p in known])
    single = np.array([_f(p, "pn_n_recordings") <= 1 for p in known])
    out: dict[str, Any] = {"results": {}}
    for name in MEASURES:
        x, rng = values(known, name), make_rng(seed, "cpc_test", name)
        ok, part = np.isfinite(x), part_of(name)
        y, names = groups_of(level[ok], mg)
        everyone = np.bincount(groups_of(level, 10**9)[0] if len(names) == 2 else groups_of(level, 0)[0], minlength=len(names))
        shown = hide_groups(dict(zip(names, np.bincount(y, minlength=len(names)))), dict(zip(names, everyone)), len(pop) - len(known))
        role = "reported" if name not in COMPARED.get(part, ()) else "main" if name == MAIN[part] else "compared"
        v = {"part": part, "role": role, **describe(x[ok], y, z[ok], names, shown, mg, st.n_bootstrap, rng)}
        out["results"][name] = v
        if "not_shown" in v or role == "reported":
            continue
        if role == "main":
            for label, m in (("CPC 1-2 against 4-5", y != 1 if len(names) == 3 else y < 0), ("one recording only", single[ok])):
                yy = (y[m] >= 1).astype(int) if label.startswith("CPC") else y[m]
                if m.any() and np.bincount(yy, minlength=2).min() >= mg:
                    est, ci = trend(x[ok][m], yy, z[ok][m], st.n_bootstrap, rng)
                    v.setdefault("sensitivity", {})[label] = {"sd_per_group_step": est, "ci": ci}
        if name in goes_on:
            v["added"] = added(cfg, rules, ps, known, name, cpc, mg, rng)
    for part in COMPARED:
        a = {n: out["results"][n]["added"] for n in COMPARED[part] if "added" in out["results"][n]}
        final = {n: v["p"] for n, v in a.items() if n == MAIN[part]}
        final.update(max_lr({n: (v.pop("lr"), v.pop("lr_permuted")) for n, v in a.items() if n != MAIN[part]}))
        for n, q in final.items():
            out["results"][n]["added"].update(p_final=q, shown=bool(q <= st.alpha))
    y, names = groups_of(level, mg)
    out["loops_of_the_network"] = {g: {k: shares(v, 5) for k, v in loop_groups([known[i] for i in np.flatnonzero(y == j)]).items()}
                                   for j, g in enumerate(names) if (y == j).sum() >= mg}  # fmt: skip
    out["betti1_curves"] = {
        "coupling, over the share of links included, minus surrogates":
            curves(known, y, names, "m1_ta_curve", np.arange(1, N_EDGES + 1) / N_EDGES, mg),
        "signal, over the radius / median distance": curves(known, y, names, "e1_curve", GRID, mg),
        "signal, linear surrogates": curves(known, y, names, "e1_curve_surr", GRID, mg)}  # fmt: skip
    return out


def added(cfg: Config, rules: dict, ps: list[dict], known: list[dict], name: str, cpc: pd.Series, min_group: int,
          rng: np.random.Generator) -> dict[str, Any]:  # fmt: skip
    """The test of one measure; for the main one also the same question asked in three other ways."""
    st, part = cfg.stats, part_of(name)
    cv = (st.n_bootstrap, st.n_splits, st.n_repeats)

    def model(who: list[dict], only: tuple[str, ...] = ()) -> tuple:
        who = [p for p in who if np.isfinite(_f(p, MEASURES[name])) and np.isfinite(cpc.get(p["id"], np.nan))]
        y, _ = groups_of(np.array([cpc[p["id"]] for p in who], float), min_group)
        whole, halves = ordinary(who, part == "signal")
        keep = [i for i, n in enumerate(ordinary_names(part == "signal")) if not only or n in only]
        x, comp = rank_normal(values(who, name)[:, None])[:, 0], rank_normal(whole[:, keep])
        z, strata = covariates(cfg, [p["id"] for p in who])
        # what the ordinary measures predict of this one in a curved way counts as ordinary too
        return who, y, x, comp, halves, z, strata, np.hstack([z, curved_prediction(x, comp), comp])

    who, y, x, comp, halves, z, strata, base = model(known)
    n_perm, keys = int(rules["cpc_test"]["n_permutations"]), None
    if name != MAIN[part]:  # patient by patient the same permutations for the four measures of a part
        keys = make_rng(cfg.project.seed, "cpc_test", "shared", part).random((n_perm, len(known)))
        keys = keys[:, np.isin([p["id"] for p in known], [p["id"] for p in who])]
    out = added_value(y, base, x, strata, rng, n_perm, *cv, keys=keys)
    out["ordinary_measures"] = comp.shape[1]
    if name != MAIN[part]:
        return out
    out["p_noise_corrected"] = noise_corrected(y, z, comp, np.stack([rank_normal(h) for h in halves]), x,
                                               rank_normal(_fill([p[f"{MEASURES[name]}_half"] for p in who])).T)
    beside = ("odds_ratio_per_sd", "odds_ratio_ci", "auroc_gain")
    if part == "coupling":
        blocks = rank_normal(_fill([[p[f"x_{b}"] for b in BLOCKS] for p in who]))
        b = added_value(y, np.hstack([base, blocks]), x, strata, rng, 0, *cv)
        out["beyond_building_blocks"] = {k: b[k] for k in beside}
    else:  # is it more than bursts?
        calm = [p for p in known if _f(p, "pn_suppression") < LITTLE_SUPPRESSION]
        g = groups_of(np.array([cpc[p["id"]] for p in calm if np.isfinite(_f(p, MEASURES[name]))], float), min_group)[0]
        if np.bincount(g, minlength=2).min() >= min_group and g.size > 2 * base.shape[1]:
            c = model(calm)
            b = added_value(c[1], c[-1], c[2], c[6], rng, 0, *cv)
            out["with_little_suppression"] = {k: b[k] for k in beside}
    f = model(known, FEWER[part])
    b = added_value(f[1], f[-1], f[2], f[6], rng, 0, *cv)
    out["with_fewer_measures"] = {"ordinary_measures": f[3].shape[1], **{k: b[k] for k in beside}}
    everyone = model(ps)
    if len(everyone[0]) > len(who):
        b = added_value(everyone[1], everyone[-1], everyone[2], everyone[6], rng, 0, *cv)
        out["with_suppressed_patients"] = {k: b[k] for k in beside}
    return out


LEFT_OUT = {"coupling": "clustering and other measures of the network pattern",
            "signal": "wave shape, network and spatial measures"}  # fmt: skip


def verdict(v: dict[str, Any], milestone: dict[str, Any]) -> list[str]:
    """What may be said about the main measure of a part: the verdict, then how to read it."""
    if "added" not in v:
        return ["NOT TESTED: " + (v.get("not_shown") or milestone.get("decision", "").removeprefix("stops: "))]
    a = v["added"]
    if not a["shown"]:
        return ["NOT SHOWN to add to ordinary measures" + ("" if a["fit_ok"] else " (the model could not be fitted)"),
                "This does not prove that there is nothing: modest effects are often missed."]  # fmt: skip
    noise = ("Also shown when the noise of the ordinary measures is taken out." if a["p_noise_corrected"] <= 0.05 else
             "Not shown when the noise of the ordinary measures is taken out. That check misses many real effects.")  # fmt: skip
    if milestone.get("low_repeatability"):
        noise += " The measure has low repeatability."
    if v["part"] == "coupling":
        ci = a["beyond_building_blocks"]["odds_ratio_ci"]
        if ci is None or ci[0] <= 1 <= ci[1]:
            return ["NETWORK STRUCTURE ADDS to ordinary measures; not shown for loops specifically",
                    "Not shown beyond triangles, 4-cliques and Betti-0.", noise]  # fmt: skip
        return ["ADDS to ordinary measures", noise, "It means the pattern of the coupling; one pair of connected sources can do the same as a ring."]
    return ["ADDS to ordinary measures", noise, "Bursts, discharges and artifacts are also `not a steady linear signal`."]


def reading(v: dict[str, Any], milestone: dict[str, Any]) -> str:
    """One line of the feasibility table."""
    if milestone.get("decision", "").startswith("stops"):
        return milestone["decision"].removeprefix("stops: ")
    if "added" not in v:
        return "not tested"
    ci = v["sd_per_group_step_ci"]
    if v["added"]["shown"]:
        return "adds" if v["role"] == "main" else "adds (exploratory)"
    return "follows CPC, not shown to add" if ci[0] > 0 or ci[1] < 0 else "no clear relation with CPC"


def table(rep: dict[str, Any], milestone: dict[str, Any]) -> list[str]:
    """The result as plain text."""
    num = lambda x: "-" if x is None or x != x else f"{x:.2f}"  # noqa: E731
    rng = lambda c: "-" if c is None else f"{num(c[0])} to {num(c[1])}"  # noqa: E731
    pv = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"  # noqa: E731
    out, res, ms = ["CPC TEST (CPC at discharge; higher = worse outcome)"], rep["results"], milestone["measures"]
    for part, main in MAIN.items():
        v, m = res[main], ms.get(main, {})
        out += ["", f"  VERDICT {part.upper()} (main measure: {main})", *(f"    {t}" for t in verdict(v, m))]
        if "added" in v:
            a, g = v["added"], v["added"]["auroc_gain"]
            q = (milestone.get("ordinary_repeatability") or {}).get(part, {})
            out.append(f"      p = {pv(a['p'])}; odds ratio per SD {num(a['odds_ratio_per_sd'])} ({rng(a['odds_ratio_ci'])})")
            out.append(f"      AUROC {num(a['auroc_ordinary'])} with {a['ordinary_measures']} ordinary measures, {num(a['auroc_with_measure'])} with this one too: "
                       f"gain {g['estimate']:+.3f} ({g['ci'][0]:+.3f} to {g['ci'][1]:+.3f})")  # fmt: skip
            out.append(f"      noise of the ordinary measures taken out: p = {pv(a['p_noise_corrected'])}; their repeatability: "
                       f"median {num(q.get('median'))}, lowest quarter {num(q.get('lowest_quarter'))}")  # fmt: skip
            for k, words in (("beyond_building_blocks", "with triangles, 4-cliques and Betti-0 as well"),
                             ("with_suppressed_patients", "with mostly suppressed patients included"),
                             ("with_little_suppression", f"only patients suppressed under {LITTLE_SUPPRESSION:.0%} of the time")):  # fmt: skip
                if k in a:
                    out.append(f"      {words}: odds ratio {num(a[k]['odds_ratio_per_sd'])} ({rng(a[k]['odds_ratio_ci'])})")
            if a["odds_ratio_per_sd"] is not None and part == "signal" and "with_little_suppression" not in a:
                out.append("      too few patients with little suppression to see whether bursts explain it")
            w = m.get("left") or {}
            if w.get("share") == w.get("share") is not None:  # neither missing nor NaN
                out.append(f"      left after the ordinary measures: {100 * w['share']:.0f} % of the differences between patients, repeatability {num(w['repeatability'])}")
            w = a["with_fewer_measures"]
            out += [f"      with only {w['ordinary_measures']} ordinary measures, without {LEFT_OUT[part]}: "
                    f"odds ratio {num(w['odds_ratio_per_sd'])} ({rng(w['odds_ratio_ci'])})",
                    "        This cannot change the verdict. If only this one is clear, the measure follows CPC but is not shown to say",
                    "        more than those measures do, and false credit is likely."]  # fmt: skip
    out += ["", "  FEASIBILITY of five standard measures. The first of each part is the main one. The other four are",
            "  exploratory and cannot change the verdict. p: each measure by itself. corrected: allows for testing four measures",
            "  (Westfall-Young). `adds` follows the corrected one; for the main measure there is nothing to correct.",
            f"    {'':20s}{'repeatable':>11s}{'unique':>8s}   {'SD per CPC step':24s}{'AUROC alone':22s}{'adds: odds ratio per SD':28s}{'p':8s}{'corrected':11s}reading"]  # fmt: skip
    for part in COMPARED:
        for n in COMPARED[part]:
            v, m, a = res[n], ms.get(n, {}), res[n].get("added")
            alone = ("-", "-") if "not_shown" in v else (f"{v['sd_per_group_step']:+.2f} ({rng(v['sd_per_group_step_ci'])})",
                                                        f"{num(v['auroc_alone'])} ({rng(v['auroc_alone_ci'])})")  # fmt: skip
            adds = ("-", "-", "-") if a is None else (f"{num(a['odds_ratio_per_sd'])} ({rng(a['odds_ratio_ci'])})", pv(a["p"]),
                                                      "" if n == MAIN[part] else pv(a["p_final"]))  # fmt: skip
            out.append(f"    {n:20s}{num(m.get('reliability')):>11s}{num(m.get('unique')):>8s}   {alone[0]:24s}{alone[1]:22s}{adds[0]:28s}{adds[1]:8s}{adds[2]:11s}{reading(v, m)}")
    first = next(iter(res.values()))["groups"]
    out += ["", "  EVERY MEASURE PER CPC GROUP: median (middle half); change per group step in SD; AUROC alone for CPC 3-5",
            f"    {'':38s}" + "".join(f"{g:32s}" for g in first) + f"{'SD per step':24s}AUROC"]  # fmt: skip
    for n, v in res.items():
        cells = [v["groups"].get(g, {}).get("q25_q50_q75") for g in first]
        out.append(f"    {n:38s}" + "".join(f"{'-' if q is None else f'{q[1]:.3g} ({q[0]:.3g} to {q[2]:.3g})':32s}" for q in cells)
                   + ("-" if "not_shown" in v else f"{v['sd_per_group_step']:+.2f} ({rng(v['sd_per_group_step_ci'])})".ljust(24)
                      + f"{num(v['auroc_alone'])} ({rng(v['auroc_alone_ci'])})"))  # fmt: skip
    out += ["    Intervals are not corrected for the number of measures: the best one looks good partly by chance.",
            "    AUROC 0.5 = no separation, below 0.5 = lower with worse outcome. Meaning of the names: docs, 2"]  # fmt: skip
    if rep.get("loops_of_the_network"):
        out += ["", "  THE LONGEST COUPLING LOOP PER CPC GROUP, share of patients (described only, no test; rounded to 5 %)"]
        for g, v in rep["loops_of_the_network"].items():
            out.append(f"    {g}: electrodes " + ", ".join(f"{k}: {x}" for k, x in v["electrodes"].items() if x != "0 %"))
            out += [f"      {n}: above own surrogates {v[n]['above']}, below {v[n]['below']}" for n in AGAINST_SURROGATES]
        out.append("    4 electrodes is also what one pair of connected sources gives, without any ring")
    return out
