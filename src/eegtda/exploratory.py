"""Two exploratory tests beside the study. They cannot change a verdict, and both are reported whatever they show.

  delta       do the coupling loops at 1-3.75 Hz add to the ordinary measures, ordinary measures of the delta network included?
  signal_10s  does the longest signal loop add when it is made from 10 s pieces with a delay up to 0.48 s (the study:
              5 s and 0.24 s), which suits slow EEG better?

Fixed on 29 December 2026, before any CPC result. In version 1.1.4 they were a separate script.
  patients      as in the study; at least 60 s of clean 10 s pieces per half for signal_10s
  adjusted for  sex, electrode layout, and the ordinary measures of the part (31 coupling, 51 signal) with their curved prediction
                of the measure. For delta also ten measures of the delta network and the longest coupling loop: without them up to
                20 % of made-up cohorts gave a false "adds"
  test          as in the study: proportional odds, likelihood ratio, permutation within strata. Two tests, corrected with Holm
  reading       corrected p <= 0.05: "may add (exploratory)"; otherwise "not shown". No test if the whole repeatability interval
                is below the study's limit
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from eegtda import milestone1 as m
from eegtda.benchmarks.graph_measures import (
    clustering_coefficient,
    fiedler_value,
    global_efficiency,
    modularity,
    weight_spread,
    weights,
)
from eegtda.config import Config
from eegtda.topology.graph_topology import DISTANCE_QUARTILE
from eegtda.utils.seeds import make_rng

TESTS = {"delta": "coupling_longest_delta", "signal_10s": "signal_longest_10s"}
TITLE = {"delta": "delta coupling loops (1-3.75 Hz)", "signal_10s": "signal loops from 10 s pieces"}
DELTA_NETWORK = ("clustering", "modularity", "efficiency", "fiedler", "link_spread", "strength_spread",
                 "coupling_nearest", "coupling_near", "coupling_far", "coupling_farthest")  # fmt: skip
SEED = {"delta": "delta", "signal_10s": "signal10"}  # the random numbers of the script of 1.1.4
MIN_PATIENTS = 100


def delta_network(z: np.ndarray) -> list[float]:
    """DELTA_NETWORK of one delta network."""
    z = np.asarray(z, dtype=float)
    w = weights(z)
    mean = float(w.sum() / (len(w) * (len(w) - 1)))
    return [clustering_coefficient(w), modularity(w), global_efficiency(w) / mean if mean > 0 else 0.0, fiedler_value(w), *weight_spread(z),
            *(float(z[DISTANCE_QUARTILE == q].mean()) for q in range(4))]  # fmt: skip


def prepare(test: str, pop: list[dict]) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray]:
    """(patients with the measure, their values, halves (n, 2), other measures)."""
    name = TESTS[test]
    k = m.MEASURES[name]
    ps = [p for p in pop if np.isfinite(m._f(p, k)) and np.isfinite(np.asarray(p.get(f"{k}_half", np.nan), float)).all()]
    if not ps:
        return [], np.empty(0), np.empty((0, 2)), np.empty((0, 0))
    x = m.ordinary(ps, test == "signal_10s")[0]
    if test == "delta":
        x = np.hstack([x, m._fill([delta_network(p["pn_delta_z"]) for p in ps]), m._fill(m.values(ps, m.LONGEST["coupling"])[:, None])])
    return ps, m.values(ps, name), np.array([p[f"{k}_half"] for p in ps], float), x


def blind(pop: list[dict], rules: dict) -> dict[str, Any]:
    """Before the CPC test: is the measure repeatable, and what is left of it? Reads no CPC."""
    out: dict[str, Any] = {}
    for test in TESTS:
        ps, y, h, x = prepare(test, pop)
        if len(ps) < MIN_PATIENTS:
            out[test] = {"goes_on": False, "decision": "no test: too few patients"}
            continue
        r = m.reliability(h)
        v: dict[str, Any] = {"n": m.near(len(ps), len(pop)), "reliability": r["reliability"], "reliability_ci": r["reliability_ci"],
                             "other_measures": f"{x.shape[1]} measures", "left": m.left_over(y, h, x)}  # fmt: skip
        if test == "delta":
            t = [m.edge_tails(p, "delta") for p in ps]
            v["links_above_surrogates"], v["below"] = (float(np.mean([q[k] for q in t])) for k in ("flag_up", "flag_lo"))
        else:
            v["electrodes_at_longest_delay"] = float(np.mean([m._f(p, "e1_longest_10s_limit") for p in ps]))
            v["rank_correlation_with_main"] = m.spearman(y, m.values(ps, m.LONGEST["signal"]))
        v["goes_on"] = bool(r["reliability_ci"][1] >= rules["gates"]["min_reliability"])
        v["decision"] = "goes on to the test" if v["goes_on"] else "no test: not repeatable enough"
        out[test] = v
    return out


def holm(p: dict[str, float]) -> dict[str, float]:
    out, top = {}, 0.0
    for i, k in enumerate(sorted(p, key=lambda k: p[k])):
        out[k] = top = max(top, min(1.0, (len(p) - i) * p[k]))
    return out


def run(cfg: Config, rules: dict, known: list[dict], goes_on: list[str], cpc: pd.Series) -> dict[str, Any]:
    """The tests; part of the CPC test. known: the analysed patients with a CPC."""
    from eegtda.cpc_test import covariates, groups_of
    from eegtda.stats.incremental import added_value

    r, st, out = rules["cpc_test"], cfg.stats, {}
    for test in goes_on:
        ps, v, _, other = prepare(test, known)
        y, names = groups_of(np.array([cpc[p["id"]] for p in ps], float), int(r["min_group"]))
        if not len(ps) or np.bincount(y, minlength=len(names)).min() < int(r["min_group"]):
            out[test] = {"p": 1.0, "not_shown": "a CPC group is too small"}
            continue
        x, comp = m.rank_normal(v[:, None])[:, 0], m.rank_normal(other)
        z, strata = covariates(cfg, [p["id"] for p in ps])
        out[test] = added_value(y, np.hstack([z, m.curved_prediction(x, comp), comp]), x, strata, make_rng(cfg.project.seed, "exploratory", SEED[test]),
                                int(r["n_permutations"]), st.n_bootstrap, st.n_splits, st.n_repeats)  # fmt: skip
    for test, p in holm({k: v["p"] for k, v in out.items()}).items():
        out[test].update(p_corrected=p, shown=bool(p <= st.alpha))
    return out


def table_blind(rep: dict[str, Any]) -> list[str]:
    out = ["", "  EXPLORATORY TESTS beside the study (cannot change a verdict; reported whatever they show)"]
    for test, v in rep.items():
        out.append(f"    {TITLE[test]}: {v['decision']}")
        if "left" not in v:
            continue
        ci, w = v["reliability_ci"], v["left"]
        out.append(f"      repeatability {v['reliability']:.2f} ({ci[0]:.2f} to {ci[1]:.2f}); "
                   + (f"patients with links above their surrogates {v['links_above_surrogates']:.0%}, below {v['below']:.0%}" if test == "delta" else
                      f"electrodes at the longest delay {v['electrodes_at_longest_delay']:.0%}; rank correlation with the longest loop from 5 s pieces {v['rank_correlation_with_main']:.2f}"))  # fmt: skip
        if w["share"] == w["share"]:
            out.append(f"      left after {v['other_measures'].replace(' ', ' other ')}: {w['share']:.0%} of the differences between patients, repeatability {w['repeatability']:.2f}; "
                       f"odds ratios under about {w['odds_ratio']:.2f} per SD will often be missed")  # fmt: skip
    return out


def table(rep: dict[str, Any], blind_part: dict[str, Any]) -> list[str]:
    out = ["", "  EXPLORATORY TESTS beside the study. They cannot change a verdict. Corrected for two tests (Holm)"]
    for test in TESTS:
        a = rep.get(test)
        if a is None:
            out.append(f"    {TITLE[test]}: {blind_part.get(test, {}).get('decision', 'no test')}")
            continue
        if "not_shown" in a or not a["fit_ok"]:
            out.append(f"    {TITLE[test]}: not tested: {a.get('not_shown', 'the model could not be fitted')}")
            continue
        c, g = a["odds_ratio_ci"], a["auroc_gain"]
        out += [f"    {TITLE[test]}: " + ("MAY ADD to ordinary measures; needs new patients to confirm" if a["shown"] else
                                          "NOT SHOWN to add. This does not prove that there is nothing"),
                f"      p = {a['p']:.3f}, corrected {a['p_corrected']:.3f}; odds ratio per SD {a['odds_ratio_per_sd']:.2f} ({c[0]:.2f} to {c[1]:.2f})",
                f"      AUROC {a['auroc_ordinary']:.2f} without, {a['auroc_with_measure']:.2f} with: gain {g['estimate']:+.3f} ({g['ci'][0]:+.3f} to {g['ci'][1]:+.3f})"]  # fmt: skip
    return out
