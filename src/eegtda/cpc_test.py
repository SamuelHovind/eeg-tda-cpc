"""The CPC test: do the loop measures that passed Milestone 1 add to the ordinary measures?

Run once, after the outcome-blind part (study.py --cpc). CPC at discharge in three groups: 1-2 / 3 / 4-5
(1-2 / 3-5 if fewer than min_group patients have CPC 3).

  added      the only test with a p-value, for the judged measures that went on. Proportional-odds model
             with sex, the ordinary measures of that part (ranks; components holding 90 % of their
             variance) and their curved prediction of the measure, without and with the measure
             (stats/incremental.py). Holm correction within each part, because each part has its own verdict.
  beside it  the same with the noise of the ordinary measures taken out; with the building blocks of the
             loops added (coupling); with the mostly suppressed patients included. No p-value counts.
  trend      change per CPC group step in SD units with sex in the model, and the AUROC alone, with
             intervals, for every measure. A trend does not answer the study question.
  classification   classify.py, per part, description only

CPC is known at discharge and care may have been withdrawn partly because of the EEG; sedation is not
recorded; only sex can be adjusted for. An association is not evidence of prognostic value.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from eegtda.classify import compare
from eegtda.config import Config
from eegtda.milestone1 import (
    BLOCKS,
    COUPLING,
    JUDGED,
    MEASURES,
    SIGNAL,
    _f,
    _fill,
    curved_prediction,
    load,
    near,
    ordinary,
    part_of,
    population,
    rank_normal,
    values,
)
from eegtda.stats.association import holm, make_strata, trend
from eegtda.stats.incremental import (
    added_value,
    auroc,
    components,
    interval,
    noise_corrected,
    resample,
)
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
    """(sex columns, permutation strata: sex x channel layout) in the order of ids."""
    from eegtda.cohort.metadata import index_recordings, load_patients

    sex = load_patients(cfg).set_index("patient_id")["sex"].reindex(ids)
    sex = sex.astype("object").where(sex.notna(), "missing").astype(str).to_numpy()
    rec = index_recordings(cfg)
    rec = rec[rec["analysed"]].sort_values(["patient_id", "file_order"])
    layout = rec.groupby("patient_id")["layout_id"].first().reindex(ids).astype(str).to_numpy()
    z = pd.get_dummies(pd.Series(sex), drop_first=True, dtype=float).to_numpy()
    return z, make_strata(pd.DataFrame({"sex": sex, "layout": layout}), cfg.stats.min_stratum_size)


def describe(x: np.ndarray, y: np.ndarray, z: np.ndarray, names: tuple[str, ...], n_all: np.ndarray, min_group: int,
             n_boot: int, rng: np.random.Generator) -> dict[str, Any]:  # fmt: skip
    """Quartiles per group, trend and AUROC alone, with intervals."""
    n = np.bincount(y, minlength=len(names))
    out: dict[str, Any] = {"groups": {g: {"n": near(int(n[k]), int(n_all[k])), **(
        {"q25_q50_q75": [float(v) for v in np.percentile(x[y == k], [25, 50, 75])]} if n[k] >= min_group else {})}
        for k, g in enumerate(names)}}  # fmt: skip
    if n.min() < min_group or np.ptp(x) == 0:
        return {**out, "not_shown": "the same value in every patient" if n.min() >= min_group else
                f"a CPC group has fewer than {min_group} patients"}  # fmt: skip
    est, ci = trend(x, y, z, n_boot, rng)
    bad = y >= 1
    boot = np.array([auroc(bad[i], x[i]) for i in (resample(bad, rng) for _ in range(n_boot))])
    return {**out, "sd_per_group_step": est, "sd_per_group_step_ci": ci, "auroc_alone": auroc(bad, x), "auroc_alone_ci": interval(boot)}


def curves(pop: list[dict], y: np.ndarray, names: tuple[str, ...], key: str, take: int, grid: np.ndarray, min_group: int) -> dict:
    """Mean Betti-1 curve per CPC group, for a figure."""
    out: dict[str, Any] = {"grid": [float(v) for v in grid]}
    c = np.array([np.asarray(p[key], float)[:take] for p in pop])
    for k, g in enumerate(names):
        v = c[(y == k) & np.isfinite(c).all(axis=1)]
        if len(v) >= min_group:
            out[g] = {"mean": v.mean(axis=0).tolist(), "standard_error": (v.std(axis=0, ddof=1) / np.sqrt(len(v))).tolist()}
    return out


def topology_vector(p: dict, part: str) -> np.ndarray:
    """All of a part's loops as one vector, each minus its surrogates, for the classifier."""
    names = [k for n, k in (COUPLING if part == "coupling" else SIGNAL).items()
             if k.startswith("m1_ta_") and k.endswith("_avg") or k.startswith("e1_") and "raw" not in k]  # fmt: skip
    long = (p["m1_ta_curve"], p["m1_ta_vec"]) if part == "coupling" else (np.asarray(p["e1_vec"]) - np.asarray(p["e1_vec_surr"]),)
    return np.concatenate([[_f(p, k) for k in names], *long]).astype(float)


def run(cfg: Config, rules: dict, goes_on: list[str]) -> dict[str, Any]:
    """The whole analysis; returns aggregates only."""
    from eegtda.cohort.metadata import eligible_ids, load_outcomes
    from eegtda.cohort.reporting import CPC_GROUPS, cpc_group, mask_steps

    r, st, seed = rules["cpc_test"], cfg.stats, cfg.project.seed
    mg, share = int(r["min_group"]), float(r["comparator_variance"])
    ids, cpc = eligible_ids(cfg), load_outcomes(cfg).set_index("patient_id")["cpc"]
    ps = load(cfg, ids)
    pop = population(ps, rules)
    known = [p for p in pop if np.isfinite(cpc.get(p["id"], np.nan))]
    steps = {"eligible (full recording on the analysis days)": ids, "enough usable minutes": [p["id"] for p in ps],
             "analysed (not suppressed most of the time)": [p["id"] for p in pop]}  # fmt: skip
    counts = [{g: sum(cpc_group(cpc.get(i, np.nan)) == g for i in v) for g in CPC_GROUPS} for v in steps.values()]
    out: dict[str, Any] = {"losses": dict(zip(steps, mask_steps(counts))), "results": {}}
    y, names = groups_of(np.array([cpc[p["id"]] for p in known], float), mg)
    n_all = np.bincount(y, minlength=len(names))
    z, _ = covariates(cfg, [p["id"] for p in known])
    single = np.array([_f(p, "pn_n_recordings") <= 1 for p in known])
    for name in MEASURES:
        x, rng = values(known, name), make_rng(seed, "cpc_test", name)
        ok = np.isfinite(x)
        v = {"part": part_of(name), **describe(x[ok], y[ok], z[ok], names, n_all, mg, st.n_bootstrap, rng)}
        out["results"][name] = v
        judged = name in JUDGED.get(v["part"], ())
        v["role"] = "tested" if name in goes_on else "judged, did not pass Milestone 1" if judged else "reported"
        if "not_shown" in v or not judged:
            continue
        for label, m in (("CPC 1-2 against 4-5", y != 1 if len(names) == 3 else y < 0), ("one recording only", single)):
            m = m & ok
            yy = (y[m] >= 1).astype(int) if label.startswith("CPC") else y[m]
            if m.any() and np.bincount(yy, minlength=2).min() >= mg:
                est, ci = trend(x[m], yy, z[m], st.n_bootstrap, rng)
                v.setdefault("sensitivity", {})[label] = {"sd_per_group_step": est, "ci": ci}
        if name in goes_on:
            v["added"] = added(cfg, rules, ps, known, name, cpc, mg, share, rng)
    for part in JUDGED:
        p = {n: v["added"]["p"] for n, v in out["results"].items() if "added" in v and v["part"] == part}
        for n, q in holm(p).items():
            out["results"][n]["added"].update(p_holm=q, shown=bool(q <= st.alpha))
    out["betti1_curves"] = {
        "coupling, over the share of links included, minus surrogates":
            curves(known, y, names, "m1_ta_curve", N_EDGES, np.arange(1, N_EDGES + 1) / N_EDGES, mg),
        "signal, over the radius / median distance": curves(known, y, names, "e1_vec", GRID.size, GRID, mg),
        "signal, linear surrogates": curves(known, y, names, "e1_vec_surr", GRID.size, GRID, mg)}  # fmt: skip
    out["classification"] = {}
    for part in JUDGED:
        top = np.array([topology_vector(p, part) for p in known])
        ok = np.isfinite(top).all(axis=1)
        bad = (y[ok] >= 1).astype(int)
        if np.bincount(bad, minlength=2).min() < mg:
            out["classification"][part] = {"not_done": f"a group has fewer than {mg} patients"}
            continue
        comp = rank_normal(ordinary([p for p, k in zip(known, ok) if k], part == "signal")[0])
        res = compare(np.hstack([comp, z[ok]]), top[ok], bad, seed, st.n_splits, n_boot=st.n_bootstrap)
        res.pop("n")
        out["classification"][part] = res
    return out


def added(cfg: Config, rules: dict, ps: list[dict], known: list[dict], name: str, cpc: pd.Series, min_group: int, share: float,
          rng: np.random.Generator) -> dict[str, Any]:  # fmt: skip
    """The test of one measure, and the same question asked in three other ways."""
    st, part = cfg.stats, part_of(name)
    cv = (st.n_bootstrap, st.n_splits, st.n_repeats)

    def model(who: list[dict]) -> tuple:
        who = [p for p in who if np.isfinite(_f(p, MEASURES[name])) and np.isfinite(cpc.get(p["id"], np.nan))]
        y, _ = groups_of(np.array([cpc[p["id"]] for p in who], float), min_group)
        whole, halves = ordinary(who, part == "signal")
        x, comp = rank_normal(values(who, name)[:, None])[:, 0], rank_normal(whole)
        z, strata = covariates(cfg, [p["id"] for p in who])
        # what the ordinary measures predict of this one in a curved way counts as ordinary too
        base = np.hstack([z, curved_prediction(x, comp), components(comp, share)])
        return who, y, x, comp, halves, z, strata, base

    who, y, x, comp, halves, z, strata, base = model(known)
    out = added_value(y, base, x, strata, rng, int(rules["cpc_test"]["n_permutations"]), *cv)
    out["ordinary_measures"] = comp.shape[1]
    out["p_noise_corrected"] = noise_corrected(y, z, comp, np.stack([rank_normal(h) for h in halves]), x, share)
    if part == "coupling":
        blocks = rank_normal(_fill([[p[f"x_{b}"] for b in BLOCKS] for p in who]))
        b = added_value(y, np.hstack([base, blocks]), x, strata, rng, 0, *cv)
        out["beyond_building_blocks"] = {k: b[k] for k in ("odds_ratio_per_sd", "odds_ratio_ci", "auroc_gain")}
    everyone = model(ps)
    if len(everyone[0]) > len(who):
        b = added_value(everyone[1], everyone[-1], everyone[2], everyone[6], rng, 0, *cv)
        out["with_suppressed_patients"] = {k: b[k] for k in ("odds_ratio_per_sd", "odds_ratio_ci", "auroc_gain")}
    return out


def verdict(name: str, v: dict[str, Any], milestone: dict[str, Any]) -> str:
    """What may be said about one judged measure."""
    if "added" not in v:
        return "not tested: " + (v.get("not_shown") or milestone.get("decision", "").removeprefix("stops: "))
    a = v["added"]
    if not a["shown"]:
        return "NOT SHOWN to add to ordinary measures" + ("" if a["fit_ok"] else " (the model could not be fitted)")
    but = []
    if not a["p_noise_corrected"] <= 0.05:
        but.append("may be ordinary EEG measured more precisely: not shown once the noise of the ordinary measures is taken out")
    if v["part"] == "coupling":
        ci = a["beyond_building_blocks"]["odds_ratio_ci"]
        if ci is None or ci[0] <= 1 <= ci[1]:
            but.append("say structure of the network, not loops: not shown beyond triangles, 4-cliques and Betti-0")
    elif not (milestone.get("reliability_little_suppression") or 0) >= 0.5:
        but.append("may only reflect bursts: not shown to be repeatable in patients with little suppression")
    return "ADDS to ordinary measures" + "".join(f"\n      but {b}" for b in but)


def table(rep: dict[str, Any], milestone: dict[str, Any]) -> list[str]:
    """The result as plain text."""
    num = lambda x: "-" if x is None or x != x else f"{x:.2f}"  # noqa: E731
    rng = lambda c: "-" if c is None else f"{num(c[0])} to {num(c[1])}"  # noqa: E731
    out = ["CPC TEST (CPC at discharge; higher = worse outcome)", "  patients per CPC group: 1-2 / 3 / 4-5 / missing"]
    out += [f"    {' / '.join(v.values())}  {k}" for k, v in rep["losses"].items()]
    for part in JUDGED:
        out += ["", f"  {part.upper()}"]
        for n in JUDGED[part]:
            v = rep["results"][n]
            out.append(f"    {n}: {verdict(n, v, milestone['measures'].get(n, {}))}")
            if "added" in v:
                a, g = v["added"], v["added"]["auroc_gain"]
                out.append(f"      p = {a['p_holm']:.4f} (Holm within the part); odds ratio per SD {num(a['odds_ratio_per_sd'])} ({rng(a['odds_ratio_ci'])})")
                out.append(f"      AUROC {num(a['auroc_ordinary'])} with {a['ordinary_measures']} ordinary measures, {num(a['auroc_with_measure'])} with this one too: "
                           f"gain {g['estimate']:+.3f} ({g['ci'][0]:+.3f} to {g['ci'][1]:+.3f})")  # fmt: skip
                out.append(f"      noise of the ordinary measures taken out: p = {a['p_noise_corrected']:.4f}; unique share {num(milestone['measures'][n].get('unique'))}")
                for k, words in (("beyond_building_blocks", "with triangles, 4-cliques and Betti-0 as well"),
                                 ("with_suppressed_patients", "with mostly suppressed patients included")):  # fmt: skip
                    if k in a:
                        out.append(f"      {words}: odds ratio {num(a[k]['odds_ratio_per_sd'])} ({rng(a[k]['odds_ratio_ci'])})")
        c = rep["classification"][part]
        out.append("    support vector machine with all loops of this part, CPC 3-5 against 1-2, AUROC in patients not used to fit:")
        out.append(f"      not done: {c['not_done']}" if "not_done" in c else
                   f"      ordinary {num(c['ordinary']['auroc'])}, loops alone {num(c['topology']['auroc'])}, both {num(c['both']['auroc'])}; "
                   f"gain {c['gain']['estimate']:+.3f} ({c['gain']['ci'][0]:+.3f} to {c['gain']['ci'][1]:+.3f}). Description only")  # fmt: skip
    first = next(iter(rep["results"].values()))["groups"]
    out += ["", "  EVERY MEASURE PER CPC GROUP: median (middle half); change per group step in SD; AUROC alone for CPC 3-5",
            f"    {'':37s}" + "".join(f"{g:32s}" for g in first) + f"{'SD per step':24s}AUROC"]  # fmt: skip
    for n, v in rep["results"].items():
        cells = [v["groups"][g].get("q25_q50_q75") for g in first]
        out.append(f"    {n:37s}" + "".join(f"{'-' if q is None else f'{q[1]:.3g} ({q[0]:.3g} to {q[2]:.3g})':32s}" for q in cells)
                   + ("-" if "not_shown" in v else f"{v['sd_per_group_step']:+.2f} ({rng(v['sd_per_group_step_ci'])})".ljust(24)
                      + f"{num(v['auroc_alone'])} ({rng(v['auroc_alone_ci'])})"))  # fmt: skip
    out += ["    Intervals are not corrected for the number of measures: the best one looks good partly by chance.",
            "    AUROC 0.5 = no separation, below 0.5 = lower with worse outcome. Meaning of the names: docs/2_what_the_program_does.md"]  # fmt: skip
    return out
