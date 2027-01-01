"""The CPC test: do the loop measures that passed Milestone 1 add to the ordinary measures?

Run once, after the outcome-blind part (study.py --cpc). CPC at discharge in three groups: 1-2 / 3 / 4-5
(1-2 / 3-5 if fewer than min_group patients with the measure have CPC 3).

  added      the only test with a p-value. Proportional-odds model with sex, electrode layout, ALL ordinary
             measures of that part (ranks) and their curved prediction of the measure, without and with the
             measure (stats/incremental.py). Each measure is tested alone; the five main measures of a part
             share one correction (Westfall-Young: the same permutations for all, each compared with the
             largest likelihood ratio of the five) and give its verdict: it is positive if at least one is
             left. Entropy and landscape are exploratory and corrected for the two of them.
  beside each main measure   the same with the noise of the ordinary measures taken out; with the building
             blocks of the loops added (coupling); with the mostly suppressed patients included; in patients
             with little suppression (signal); and with fewer ordinary measures, without those that describe
             the pattern or wave shape themselves. These say how to read the verdict; they do not change it.
  exploratory  delta coupling loops and signal loops from 10 s pieces (exploratory.py), corrected for two tests.
  figures    mean Betti-1 curve, persistence image and landscape per CPC group (scripts/loop_figures.py).
  trend      change per CPC group step in SD units with sex and layout in the model, and the AUROC alone,
             with intervals, for every measure. A trend does not answer the study question.

CPC is known at discharge and care may have been withdrawn partly because of the EEG; sedation is not
recorded; only sex can be adjusted for. An association is not evidence of prognostic value.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from eegtda import exploratory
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
from eegtda.topology.m1 import IMAGE_BINS, LANDSCAPE_RANKS
from eegtda.topology.one_electrode import BIRTH_STEP, GRID, LANDSCAPE_GRID, LENGTH_STEP
from eegtda.topology.one_electrode import IMAGE_BINS as SIGNAL_BINS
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
    """Mean curve, landscape or image per CPC group, for a figure."""
    out: dict[str, Any] = {"grid": [float(v) for v in grid]}
    c = np.array([np.asarray(p[key], float) for p in pop])
    for k, g in enumerate(names):
        v = c[(y == k) & np.isfinite(c.reshape(len(c), -1)).all(axis=1)]
        if len(v) >= min_group:
            out[g] = {"mean": v.mean(axis=0).tolist(), "standard_error": (v.std(axis=0, ddof=1) / np.sqrt(len(v))).tolist()}
    return out


def run(cfg: Config, rules: dict, goes_on: list[str], exploratory_goes_on: tuple[str, ...] = ()) -> dict[str, Any]:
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
        role = "reported" if name not in COMPARED.get(part, ()) else "main" if name in MAIN[part] else "compared"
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
        for main in (True, False):  # two families, each with its own correction
            final = max_lr({n: (v.pop("lr"), v.pop("lr_permuted")) for n, v in a.items() if (n in MAIN[part]) is main})
            for n, q in final.items():
                a[n].update(p_final=q, shown=bool(q <= st.alpha))
    out["exploratory"] = exploratory.run(cfg, rules, known, exploratory_goes_on, cpc)
    y, names = groups_of(level, mg)
    out["loops_of_the_network"] = {g: {k: shares(v, 5) for k, v in loop_groups([known[i] for i in np.flatnonzero(y == j)]).items()}
                                   for j, g in enumerate(names) if (y == j).sum() >= mg}  # fmt: skip
    out["betti1_curves"] = {
        "coupling, over the share of links included, minus surrogates":
            curves(known, y, names, "m1_ta_curve", np.arange(1, N_EDGES + 1) / N_EDGES, mg),
        "signal, over the radius / median distance": curves(known, y, names, "e1_curve", GRID, mg),
        "signal, linear surrogates": curves(known, y, names, "e1_curve_surr", GRID, mg)}  # fmt: skip
    steps = np.arange(IMAGE_BINS) / IMAGE_BINS
    out["landscapes"] = {"coupling": curves(known, y, names, "m1_ta_landscape_layers", LANDSCAPE_RANKS / N_EDGES, mg),
                         "signal": curves(known, y, names, "e1_landscape_layers", LANDSCAPE_GRID, mg)}  # fmt: skip
    out["persistence_images"] = {  # [birth][length]; grid and grid_length: lower edge of each cell
        "coupling": {**curves(known, y, names, "m1_ta_image", steps, mg), "grid_length": steps.tolist()},
        "signal": {**curves(known, y, names, "e1_image", np.arange(SIGNAL_BINS) * BIRTH_STEP, mg),
                   "grid_length": (np.arange(SIGNAL_BINS) * LENGTH_STEP).tolist()}}  # fmt: skip
    return out


def added(cfg: Config, rules: dict, ps: list[dict], known: list[dict], name: str, cpc: pd.Series, min_group: int,
          rng: np.random.Generator) -> dict[str, Any]:  # fmt: skip
    """The test of one measure; for a main one also the same question asked in three other ways."""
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
    n_perm = int(rules["cpc_test"]["n_permutations"])
    # patient by patient the same permutations for all measures of a part
    keys = make_rng(cfg.project.seed, "cpc_test", "shared", part).random((n_perm, len(known)))
    keys = keys[:, np.isin([p["id"] for p in known], [p["id"] for p in who])]
    out = added_value(y, base, x, strata, rng, n_perm, *cv, keys=keys)
    out["ordinary_measures"] = comp.shape[1]
    if name not in MAIN[part]:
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


def verdict(part: str, res: dict[str, Any], ms: dict[str, Any]) -> list[str]:
    """What may be said about the five main measures of a part: the verdict, then how to read it."""
    short = lambda names: ", ".join(n.removeprefix(f"{part}_") for n in names)  # noqa: E731
    tested = {n: res[n]["added"] for n in MAIN[part] if "added" in res[n]}
    stopped = {n: res[n].get("not_shown") or ms.get(n, {}).get("decision", "").removeprefix("stops: ") for n in MAIN[part] if n not in tested}
    notes = [f"Not tested: {n.removeprefix(part + '_')} ({why})" for n, why in stopped.items()]
    if not tested:
        return ["NOT TESTED: no main measure went on", *notes]
    notes += [f"The model could not be fitted for: {short(bad)}" for bad in [[n for n, a in tested.items() if not a["fit_ok"]]] if bad]
    found = [n for n, a in tested.items() if a["shown"]]
    if not found:
        return ["NOT SHOWN to add to ordinary measures", "This does not prove that there is nothing: modest effects are often missed.", *notes]
    steady = [n for n in found if tested[n]["p_noise_corrected"] <= 0.05]
    how = [f"Also shown when the noise of the ordinary measures is taken out: {short(steady) or 'none'}."
           + ("" if len(steady) == len(found) else " That check misses many real effects.")]  # fmt: skip
    how += [f"Low repeatability: {short(low)}." for low in [[n for n in found if ms.get(n, {}).get("low_repeatability")]] if low]
    if part == "signal":
        return [f"LOOPS ADD to ordinary measures, through: {short(found)}", *how, "Bursts, discharges and artifacts are also `not a steady linear signal`.", *notes]
    ci = {n: tested[n]["beyond_building_blocks"]["odds_ratio_ci"] for n in found}
    beyond = [n for n, c in ci.items() if c is not None and not c[0] <= 1 <= c[1]]
    if not beyond:
        return [f"NETWORK STRUCTURE ADDS to ordinary measures, through: {short(found)}; not shown for loops specifically",
                "Not shown beyond triangles, 4-cliques and Betti-0.", *how, *notes]  # fmt: skip
    return [f"LOOPS ADD to ordinary measures, through: {short(found)}", f"Beyond triangles, 4-cliques and Betti-0 too: {short(beyond)}.", *how,
            "It means the pattern of the coupling; one pair of connected sources can do the same as a ring.", *notes]  # fmt: skip


def beside(part: str, res: dict[str, Any], ms: dict[str, Any], num, rng, pv) -> list[str]:
    """The five main measures of a part and the same question asked in other ways, as a table."""
    tested = {n: res[n]["added"] for n in MAIN[part] if "added" in res[n]}
    if not tested:
        return []
    third, words = (("beyond_building_blocks", "+ building blocks") if part == "coupling" else ("with_little_suppression", "little suppression"))
    a, odds = next(iter(tested.values())), lambda v: "-" if v is None else f"{num(v['odds_ratio_per_sd'])} ({rng(v['odds_ratio_ci'])})"
    few = f"{a['with_fewer_measures']['ordinary_measures']} ordinary"
    out = [f"      AUROC {num(a['auroc_ordinary'])} with sex, layout and {a['ordinary_measures']} ordinary measures. Odds ratios per SD with 95 % interval:",
           f"      {'':12s}{'p':8s}{'corrected':11s}{'odds ratio':22s}{'AUROC gain':26s}{'noise out: p':14s}{words:22s}{'+ suppressed':22s}{few:22s}left (repeatable)"]  # fmt: skip
    for n, v in tested.items():
        g, w = v["auroc_gain"], ms.get(n, {}).get("left") or {}
        left = f"{100 * w['share']:.0f} % ({num(w['repeatability'])})" if w.get("share") == w.get("share") is not None else "-"
        out.append(f"      {n.removeprefix(part + '_'):12s}{pv(v['p']):8s}{pv(v['p_final']):11s}{odds(v):22s}"
                   f"{g['estimate']:+.3f} ({g['ci'][0]:+.3f} to {g['ci'][1]:+.3f})".ljust(85)
                   + f"{pv(v['p_noise_corrected']):14s}{odds(v.get(third)):22s}{odds(v.get('with_suppressed_patients')):22s}{odds(v['with_fewer_measures']):22s}{left}")  # fmt: skip
    return out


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
    for part in MAIN:
        q = (milestone.get("ordinary_repeatability") or {}).get(part, {})
        out += ["", f"  VERDICT {part.upper()} (five main measures, one shared correction)", *(f"    {t}" for t in verdict(part, res, ms)),
                *beside(part, res, ms, num, rng, pv),
                f"      repeatability of the ordinary measures: median {num(q.get('median'))}, lowest quarter {num(q.get('lowest_quarter'))}"]  # fmt: skip
        if part == "signal" and any("added" in res[n] and "with_little_suppression" not in res[n]["added"] for n in MAIN[part]):
            out.append("      too few patients with little suppression to see whether bursts explain it")
    out += ["", "    corrected: allows for testing five measures (Westfall-Young); it alone decides. noise out: the noise of the ordinary",
            f"    measures taken out. + building blocks: with triangles, 4-cliques and Betti-0 as well. little suppression: only patients suppressed under {LITTLE_SUPPRESSION:.0%}",
            "    of the time. + suppressed: with the mostly suppressed patients included. fewer ordinary measures: without clustering and other",
            "    measures of the network pattern (coupling), or wave shape, network and spatial measures (signal). If only that one is clear, the",
            "    measure follows CPC but is not shown to say more than those do. left: what the ordinary measures do not explain. None of",
            "    these can change the verdict."]  # fmt: skip
    out += ["", "  FEASIBILITY of seven measures. The first five of each part are the main ones. Entropy and landscape are exploratory and",
            "  cannot change the verdict; their correction is for the two of them. p: each measure by itself. `adds` follows the corrected one.",
            f"    {'':20s}{'repeatable':>11s}{'unique':>8s}   {'SD per CPC step':24s}{'AUROC alone':22s}{'adds: odds ratio per SD':28s}{'p':8s}{'corrected':11s}reading"]  # fmt: skip
    for part in COMPARED:
        for n in COMPARED[part]:
            v, m, a = res[n], ms.get(n, {}), res[n].get("added")
            alone = ("-", "-") if "not_shown" in v else (f"{v['sd_per_group_step']:+.2f} ({rng(v['sd_per_group_step_ci'])})",
                                                        f"{num(v['auroc_alone'])} ({rng(v['auroc_alone_ci'])})")  # fmt: skip
            adds = ("-", "-", "-") if a is None else (f"{num(a['odds_ratio_per_sd'])} ({rng(a['odds_ratio_ci'])})", pv(a["p"]),
                                                      pv(a["p_final"]))  # fmt: skip
            out.append(f"    {n:20s}{num(m.get('reliability')):>11s}{num(m.get('unique')):>8s}   {alone[0]:24s}{alone[1]:22s}{adds[0]:28s}{adds[1]:8s}{adds[2]:11s}{reading(v, m)}")
    out += exploratory.table(rep.get("exploratory", {}), milestone.get("exploratory", {}))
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
