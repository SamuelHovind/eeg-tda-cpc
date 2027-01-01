"""Milestone 1: which loop measures are good enough to be tested against CPC? Reads no CPC.

The same seven measures are judged in both parts. Five describe the loops and are the MAIN measures: how many
(number), the longest, the total length, the spread of the lengths, and the place (when they open). Together
they give the verdict of their part. Entropy and landscape area are compared with them. Each goes on when it is
  reliable     the interval of the repeatability of the two halves of the recording reaches min_reliability;
               a value under it is labelled "low repeatability" (a strict limit stopped true effects without
               preventing false ones)
and, for the coupling part, when the networks themselves hold coupling:
  measurable   more patients have links above their surrogates than below (min_excess)
  calibrated   not too many links below the surrogates, which would mean that they fit badly
Beside this, for reading the result: what is `left` of each main measure after the ordinary ones, and `unique`, the share of the repeatable variance that the ordinary
measures do not predict in the other half of the recording (the best of three predictions: straight
line on values, on ranks, and curved). It depends on the list, falls with better ordinary measures and
is too high with few patients, so it decides nothing.

The ordinary measures (ORDINARY for both parts, plus SPATIAL_MEASURES for the signal part) and why each
is there: docs/6_ordinary_measures_and_sources.md. The numbers of triangles and 4-cliques and Betti-0 are what loops
are built from; they are reported on their own (BLOCKS).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

from eegtda.benchmarks.graph_measures import (
    DENSITIES,
    clique_features,
    clustering_coefficient,
    fiedler_value,
    global_efficiency,
    modularity,
    weight_spread,
    weights,
)
from eegtda.benchmarks.signal_measures import SIGNAL_MEASURES, SPATIAL_MEASURES
from eegtda.cohort.metadata import eligible_ids
from eegtda.cohort.reporting import shares
from eegtda.config import Config
from eegtda.connectivity.pooled import choose_windows, pair_dominance
from eegtda.paths import Paths
from eegtda.stats.prediction import cv_r2
from eegtda.topology.graph_topology import DISTANCE_QUARTILE, residual
from eegtda.topology.m1 import N_MAIN, thresholds
from eegtda.topology.m1 import STANDARD as COUPLING_STANDARD
from eegtda.topology.one_electrode import MEASURES as SIGNAL_ALL
from eegtda.topology.one_electrode import STANDARD as SIGNAL_STANDARD
from eegtda.topology.one_electrode import key
from eegtda.utils.files import whole

NETWORK = ("mean_coupling", "clustering", "modularity", "efficiency", "fiedler", "link_spread", "strength_spread",
           "pair_count", "pair_dominance", "coupling_nearest", "coupling_near", "coupling_far", "coupling_farthest",
           "mean_delta_coupling")  # fmt: skip
FACTS = ("suppression", "span_min", "day")
ORDINARY = (*NETWORK, *SIGNAL_MEASURES, *FACTS)
# without the measures that describe the same pattern or wave shape as the loops: the second result beside each verdict
SIMPLE = ("mean_coupling", "coupling_nearest", "coupling_near", "coupling_far", "coupling_farthest", "mean_delta_coupling",
          *SIGNAL_MEASURES, *FACTS)  # fmt: skip
SPECTRUM = ("log_amplitude", "log_share_0.5_4", "log_share_4_8", "log_share_8_13", "log_share_13_30", "spectral_slope",
            "spectral_entropy", *FACTS)  # fmt: skip
FEWER = {"coupling": SIMPLE, "signal": SPECTRUM}
BLOCKS = ("betti0", "triangles", "four_cliques")
MINUTES = (6, 8, 10, 12, 14, 16, 20)
LITTLE_SUPPRESSION = 0.05  # share of the time
FOUND_IN_80 = 1.3  # the formula in `left_over` is too optimistic: effects of its size were found in 61 % of made-up cohorts, not 80 %
SHARED_CUT = 7.0  # likelihood ratio that the strongest of five measures must reach after the shared correction: 6.5-7.6 in made-up cohorts
AGAINST_SURROGATES = ("coupling_longest", "coupling_longest_5plus")  # patients above and below their own

# name in the reports -> key in the patient's data; `<key>_half` holds the two halves
COUPLING = {
    **{f"coupling_{c.removesuffix('_avg')}": f"m1_ta_{c}" for c in COUPLING_STANDARD},
    **{f"coupling_{c}_{b}": f"m1_{k}_{c}_avg" for b, k in (("distance_corrected", "dist"), ("theta", "theta"),
                                                          ("alpha", "alpha"), ("delta", "delta")) for c in ("longest", "total")},
    "coupling_longest_5plus": "m1_ta_longest5_avg", "coupling_longest_single": "m1_ta_maxlog", "coupling_loop_electrodes": "m1_ta_loop_nodes",
}  # fmt: skip
SIGNAL = {**{f"signal_{c}": key(c) for c in SIGNAL_ALL}, "signal_all19_betti0": "dl_betti0", "signal_longest_10s": "e1_longest_10s"}
OTHER = {**{b: f"x_{b}" for b in BLOCKS}, **{f"mean_coupling_{b}": f"x_mean_{b}" for b in ("theta", "alpha", "delta")}}
MEASURES = {**COUPLING, **SIGNAL, **OTHER}
COMPARED = {"coupling": tuple(f"coupling_{c.removesuffix('_avg')}" for c in COUPLING_STANDARD),
            "signal": tuple(f"signal_{c}" for c in SIGNAL_STANDARD)}  # fmt: skip
MAIN = {part: names[:N_MAIN] for part, names in COMPARED.items()}  # the verdict of each part rests on these five together
LONGEST = {part: f"{part}_longest" for part in COMPARED}


def part_of(name: str) -> str:
    return "signal" if name in SIGNAL else "coupling" if name in COUPLING else "network"


def load(cfg: Config, ids: list[str]) -> list[dict[str, Any]]:
    """What Stages 3 and 4 saved for the patients who have it, with the building blocks added."""
    paths, out = Paths.from_config(cfg), []
    for pid in ids:
        c, t = paths.connectivity(pid), paths.topology(pid)
        if not (c.exists() and t.exists()):
            continue
        with np.load(c) as a, np.load(t) as b:
            d = {k: a[k] for k in a.files if k.startswith(("pn_", "dl_spatial"))}  # not dl_x: large
            d.update({k: b[k] for k in b.files})
        g = DENSITIES.size
        f = np.array([clique_features(residual(np.asarray(z, float))) for z in (d["pn_ta_z"], *d["pn_ta_halves"])])
        for k, v in (("triangles", f[:, :g].mean(1)), ("four_cliques", f[:, g : 2 * g].mean(1)), ("betti0", f[:, -1])):
            d[f"x_{k}"], d[f"x_{k}_half"] = v[0], v[1:]
        for k in ("theta", "alpha", "delta"):
            has = f"pn_{k}_z" in d
            d[f"x_mean_{k}"] = np.mean(d[f"pn_{k}_z"]) if has else np.nan
            d[f"x_mean_{k}_half"] = np.mean(d[f"pn_{k}_halves"], axis=1) if has else np.full(2, np.nan)
        d["id"] = pid
        out.append(d)
    return out


def population(ps: list[dict], rules: dict) -> list[dict]:
    """Patients who are not suppressed most of the time."""
    return [p for p in ps if _f(p, "pn_suppression") < float(rules["population_suppression_max"])]


def values(ps: list[dict], name: str) -> np.ndarray:
    return np.array([_f(p, MEASURES[name]) for p in ps])


def _share(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.mean(x)) if x.size else float("nan")


def _f(p: dict, key: str) -> float:
    return float(p.get(key, np.nan))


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


def network_measures(z: np.ndarray, signed: np.ndarray, pairs: float, delta: float) -> list[float]:
    """NETWORK of one network of debiased wPLI squared."""
    return list(_network_measures(np.asarray(z, float).tobytes(), np.asarray(signed, float).tobytes(), float(pairs), float(delta)))


@lru_cache(maxsize=8192)  # every loop measure is tested against the same ordinary measures of the same patients
def _network_measures(z: bytes, signed: bytes, pairs: float, delta: float) -> tuple[float, ...]:
    z, signed = np.frombuffer(z), np.frombuffer(signed)
    w = weights(z)
    m = float(w.sum() / (len(w) * (len(w) - 1)))
    return (float(z.mean()), clustering_coefficient(w), modularity(w), global_efficiency(w) / m if m > 0 else 0.0,
            fiedler_value(w), *weight_spread(z), pairs, pair_dominance(signed) if pairs >= 1 else 0.0,
            *(float(z[DISTANCE_QUARTILE == q].mean()) for q in range(4)), delta)  # fmt: skip


def _fill(x) -> np.ndarray:
    """Missing values -> column median."""
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    med = np.array([np.median(c[k]) if k.any() else 0.0 for c, k in zip(x.T, ok.T)])
    return np.where(ok, x, med)


def ordinary(ps: list[dict], signal: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Whole-recording (n, F) and per-half (2, n, F) ordinary measures; missing values -> column median."""
    def row(p: dict, i: int | None) -> list[float]:
        pick = (lambda k: p[k]) if i is None else (lambda k: p[f"{k}_halves"][i])
        delta = p["x_mean_delta"] if i is None else p["x_mean_delta_half"][i]
        return [*network_measures(p["pn_ta_z"] if i is None else p["pn_ta_halves"][i], pick("pn_ta_signed"),
                                  float(pick("pn_pair_count")), delta), *pick("pn_signal"), float(pick("pn_suppression")),
                float(pick("pn_span_min")), float(pick("pn_day")),
                *(pick("dl_spatial") if signal else ())]  # fmt: skip

    return _fill([row(p, None) for p in ps]), np.stack([_fill([row(p, i) for p in ps]) for i in range(2)])


def ordinary_names(signal: bool) -> tuple[str, ...]:
    return (*ORDINARY, *SPATIAL_MEASURES) if signal else ORDINARY


def ordinary_repeatability(halves: np.ndarray, signal: bool) -> dict[str, float]:
    """How repeatable the ordinary measures are (median and lowest quarter; the FACTS left out). When they
    are noisy, a loop measure of the same thing can seem to add to them."""
    r = [reliability(halves[:, :, i].T, 2)["reliability"] for i, n in enumerate(ordinary_names(signal)) if n not in FACTS]
    r = [0.0 if x != x else x for x in r]  # no agreement at all
    return {"median": float(np.median(r)), "lowest_quarter": float(np.quantile(r, 0.25))}


def rank_normal(x: np.ndarray) -> np.ndarray:
    """Columns replaced by normal scores of their ranks: no outliers, any monotone relation linear."""
    return ndtri((np.apply_along_axis(rankdata, 0, np.asarray(x, float)) - 0.5) / len(x))


def curved_prediction(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(n, 2) out-of-fold predictions of y that can follow curved relations, which the ridge
    regression cannot: extremely randomised trees, which find a bend in one
    comparator, and a ridge on the squares and products of the comparators' first 8 principal
    components, which finds a bend in what many comparators share."""
    from sklearn.decomposition import PCA
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    y, x = np.asarray(y, float), rank_normal(np.asarray(x, float))
    out = np.empty((len(y), 2))
    k = min(8, x.shape[1])
    for train, test in KFold(5, shuffle=True, random_state=0).split(x):
        trees = ExtraTreesRegressor(200, min_samples_leaf=2, max_features=0.4, random_state=0)
        bend = make_pipeline(PCA(k, random_state=0), StandardScaler(), PolynomialFeatures(2, include_bias=False),
                             StandardScaler(), RidgeCV(np.logspace(-1, 4, 16)))  # fmt: skip
        for j, m in enumerate((trees, bend)):
            out[test, j] = m.fit(x[train], y[train]).predict(x[test])
    return out


def curved_r2(y: np.ndarray, x: np.ndarray) -> float:
    y = np.asarray(y, float)
    if len(y) < 50 or np.ptp(y) == 0:
        return float("nan")
    err = ((y[:, None] - curved_prediction(y, x)) ** 2).sum(axis=0).min()
    return float(1 - err / ((y - y.mean()) ** 2).sum())


def best_r2(y: np.ndarray, x: np.ndarray) -> float:
    """The best prediction of y from the comparators: straight-line from their values, straight-line
    from their ranks, or curved."""
    v = [r for r in (cv_r2(y, x), cv_r2(y, rank_normal(x)), curved_r2(y, x)) if np.isfinite(r)]
    return max(0.0, *v) if v else float("nan")


def uniqueness(y: np.ndarray, h: np.ndarray, whole: np.ndarray, halves: np.ndarray, rel: dict) -> float:
    """Share of the repeatable variance of a measure (y; halves h) that `halves` of others do not predict."""
    cross = [best_r2(h[:, 1], halves[0]), best_r2(h[:, 0], halves[1])]
    r = rel["split_half_r"]
    return float(1 - np.mean(cross) / r) if r > 0 and np.isfinite(cross).all() else float("nan")


def left_over(y: np.ndarray, h: np.ndarray, whole: np.ndarray, cut: float = ndtri(0.975) ** 2) -> dict[str, float]:
    """What the CPC test has to work with, on ranks as there, without CPC. y: the measure; h: its halves;
    whole: ordinary measures.
      share          of the differences between patients that the ordinary measures do not explain
      repeatability  of that rest in the two halves; before: of the measure itself, on ranks
      odds_ratio     per SD, about the smallest that is found in 80 % of cohorts of this size, if 40 / 10 / 50 %
                     have CPC 1-2 / 3 / 4-5 (information of a proportional-odds model, Whitehead 1993), raised to the power
                     FOUND_IN_80. Still too low when the ordinary measures explain CPC very well. cut: the
                     likelihood ratio needed (default: one test at 5 %; SHARED_CUT for the main measures)."""
    n, c = len(y), np.column_stack([np.ones(len(y)), rank_normal(whole)])
    q = np.linalg.svd(c, full_matrices=False)
    q = q[0][:, q[1] > 1e-9 * q[1][0]]
    free = n - q.shape[1]
    if free < 20 or np.ptp(y) == 0 or (np.ptp(h, axis=0) == 0).any():
        return {k: float("nan") for k in ("share", "repeatability", "repeatability_before", "odds_ratio")}
    v = rank_normal(np.column_stack([y, h]))
    rest = v - q @ (q.T @ v)
    share = min(1.0, float((rest[:, 0] ** 2).sum() / free / v[:, 0].var()))
    info = free * share * (1 - 0.4**3 - 0.1**3 - 0.5**3) / 3
    return {"share": share, "repeatability": sb(float(np.corrcoef(rest[:, 1:].T)[0, 1])),
            "repeatability_before": sb(float(np.corrcoef(v[:, 1:].T)[0, 1])),
            "odds_ratio": float(np.exp(FOUND_IN_80 * (np.sqrt(cut) + ndtri(0.8)) / np.sqrt(info)))}  # fmt: skip


def minutes_table(cfg: Config, ids: list[str]) -> dict[str, Any]:
    """How many patients could give N usable minutes, and how close together (outcome-blind)."""
    paths = Paths.from_config(cfg)
    tabs = [pd.read_parquet(paths.windows(i)) for i in ids if paths.windows(i).exists()]
    out: dict[str, Any] = {"n_patients": len(tabs)}
    for m in MINUTES:
        info = [i for pos, i in (choose_windows(t, int(round(m * 60 / cfg.windows.length_s))) for t in tabs) if pos.size]
        one = [i["span_min"] for i in info if i["n_recordings"] == 1]
        out[f"{m}_min"] = {"n": len(info), "n_one_recording": len(one),
                           "median_span_min": float(np.median(one)) if one else float("nan")}  # fmt: skip
    return out


def longest_minutes(tab: dict[str, Any], base: int, keep: float) -> int:
    """The longest N in `tab` that keeps at least `keep` of the patients who have `base` minutes."""
    n0 = tab[f"{base}_min"]["n"]
    ok = [m for m in MINUTES if m >= base and n0 and tab[f"{m}_min"]["n"] >= keep * n0]
    return max(ok) if ok else base


def loop_groups(ps: list[dict]) -> dict[str, dict[str, int]]:
    """Counts of patients, described only: electrodes in the longest coupling loop (one network, no noisy
    copies), and the longest loop against the patient's own surrogates (rank p <= 0.05 on each side, so
    about 5 % of patients are above and 5 % below by chance)."""
    size = np.array([_f(p, MEASURES["coupling_loop_electrodes"]) for p in ps])
    out = {"electrodes": {"4": int((size == 4).sum()), "5": int((size == 5).sum()), "6 or more": int((size > 5).sum()),
                          "no loop": int(np.isnan(size).sum())}}  # fmt: skip
    for name in AGAINST_SURROGATES:
        up, low = (np.array([_f(p, f"{MEASURES[name]}_p_{t}") for p in ps]) <= 0.05 for t in ("upper", "lower"))
        out[name] = {"above": int(up.sum()), "below": int(low.sum()), "neither": int((~up & ~low).sum())}
    return out


def near(n: int, total: int) -> int | str:
    """n, unless it differs from a total shown elsewhere by 1-4: then the few could be worked out."""
    return f"up to {total}" if 0 < total - n < 5 else n


def analyse(ps: list[dict], rules: dict) -> dict[str, Any]:
    g, pop = rules["gates"], population(ps, rules)
    rep: dict[str, Any] = {"n": len(pop), "measures": {}, "goes_on": []}
    if len(pop) < 5:
        return rep
    for band in ("ta", "theta", "alpha", "delta"):
        t = [edge_tails(p, band) for p in pop if f"pn_{band}_z" in p]
        up, lo = _share([x["flag_up"] for x in t]), _share([x["flag_lo"] for x in t])
        rep["coupling_" + {"ta": "main_band"}.get(band, band)] = {
            "patients_with_links_above_surrogates": up, "below": lo, "excess": up - lo,
            "links_below_surrogates": _share([x["l"] for x in t])}  # fmt: skip
    main = rep["coupling_main_band"]
    main["measurable"] = bool(main["excess"] >= g["min_excess"])
    main["calibrated"] = bool(main["links_below_surrogates"] <= g["max_lower_tail"])
    lists = {part: ordinary(pop, part == "signal") for part in ("coupling", "signal")}
    blocks, blocks_h = _fill([[p[f"x_{b}"] for b in BLOCKS] for p in pop]), \
        np.stack([_fill([[p[f"x_{b}_half"][i] for b in BLOCKS] for p in pop]) for i in range(2)])  # fmt: skip
    calm = np.array([_f(p, "pn_suppression") < LITTLE_SUPPRESSION for p in pop])
    for name, k in MEASURES.items():
        if not any(f"{k}_half" in p for p in pop):
            continue
        y = values(pop, name)
        h = np.array([np.asarray(p.get(f"{k}_half", [np.nan] * 2), float) for p in pop])
        ok = np.isfinite(y) & np.isfinite(h).all(axis=1)
        part, rel = part_of(name), reliability(h)
        v: dict[str, Any] = {"part": part, "n": near(int(ok.sum()), len(pop)), "mean": float(y[ok].mean()) if ok.any() else None,
                             "sd": float(y[ok].std()) if ok.any() else None, "reliability": rel["reliability"],
                             "reliability_ci": rel["reliability_ci"]}  # fmt: skip
        rep["measures"][name] = v
        if name not in COMPARED.get(part, ()):
            continue
        whole, halves = lists[part]
        v["role"] = "main" if name in MAIN[part] else "compared"
        v["unique"] = uniqueness(y[ok], h[ok], whole[ok], halves[:, ok], rel)
        if name in MAIN[part]:
            v["left"] = left_over(y[ok], h[ok], whole[ok], SHARED_CUT)
        if name in MAIN["coupling"]:
            v["unique_beyond_building_blocks"] = uniqueness(y[ok], h[ok], np.hstack([whole, blocks])[ok],
                                                            np.concatenate([halves, blocks_h], axis=2)[:, ok], rel)  # fmt: skip
        if part == "signal":
            c = calm & ok
            v["reliability_little_suppression"] = reliability(h[c])["reliability"] if c.sum() >= 50 else None
        rho = {m: spearman(y, whole[:, i]) for i, m in enumerate(ordinary_names(part == "signal"))}
        v["most_like"] = dict(sorted(rho.items(), key=lambda kv: -abs(np.nan_to_num(kv[1])))[:5])
        why = [f"coupling not {k}" for k in ("measurable", "calibrated") if part == "coupling" and not main[k]]
        why += [] if rel["reliability_ci"][1] >= g["min_reliability"] else ["not repeatable enough"]
        v["low_repeatability"] = not rel["reliability"] >= g["min_reliability"]
        v["decision"] = "stops: " + ", ".join(why) if why else "goes on to the CPC test" + (" (low repeatability)" if v["low_repeatability"] else "")
        rep["goes_on"] += [] if why else [name]
    rep["loops_of_the_network"] = {**{k: shares(v, 1) for k, v in loop_groups(pop).items()},
                                   "surrogates_with_4_electrodes": _share([_f(p, "m1_ta_loop4_surr") for p in pop])}  # fmt: skip
    from eegtda import exploratory  # it uses this module

    rep["exploratory"] = exploratory.blind(pop, rules)
    rep["enough_patients_for_unique"] = len(pop) >= int(g["min_patients_unique"])
    rep["ordinary_measures"] = {part: x[0].shape[1] for part, x in lists.items()}
    rep["ordinary_repeatability"] = {part: ordinary_repeatability(x[1], part == "signal") for part, x in lists.items()}
    return rep


def table(rep: dict[str, Any]) -> list[str]:
    """The report as plain text."""
    out = [f"REPEATABILITY AND UNIQUENESS ({rep['n']} patients; no CPC used)"]
    if not rep["measures"]:
        return [*out, "  too few patients"]
    f = lambda x: "    -" if x is None or x != x else f"{x:5.2f}"  # noqa: E731
    m = rep["coupling_main_band"]
    out += [f"  coupling 4-13 Hz: measurable {'yes' if m['measurable'] else 'NO'} (excess {m['excess']:+.2f}), "
            f"calibrated {'yes' if m['calibrated'] else 'NO'} (links below surrogates {m['links_below_surrogates']:.3f})",
            "  excess in other bands: " + ", ".join(f"{b} {rep[f'coupling_{b}']['excess']:+.2f}" for b in ("theta", "alpha", "delta")),
            "", f"  {'measure':20s}{'repeatable (95 % interval)':>30s}{'unique':>8s}   decision"]  # fmt: skip
    shown = {n: v for n, v in rep["measures"].items() if "role" in v}
    for n, v in shown.items():
        ci = v["reliability_ci"]
        out.append(f"  {n:20s}{f(v['reliability']):>12s} ({f(ci[0]).strip()} to {f(ci[1]).strip()}){'':4s}{f(v['unique']):>8s}   {v['decision']}")
        if "unique_beyond_building_blocks" in v:
            out.append(f"  {'':20s}unique beyond triangles, 4-cliques and Betti-0 too: {f(v['unique_beyond_building_blocks']).strip()}")
        if "reliability_little_suppression" in v:
            out.append(f"  {'':20s}repeatable in patients suppressed under {LITTLE_SUPPRESSION:.0%} of the time: {f(v['reliability_little_suppression']).strip()}")
    out += ["", "  WHAT IS LEFT OF THE MAIN MEASURES AFTER THE ORDINARY ONES (on ranks, as in the CPC test)"]
    for part, names in MAIN.items():
        left = {n: w for n in names for w in [shown.get(n, {}).get("left") or {}] if w.get("share") == w.get("share") is not None}  # neither missing nor NaN
        out += [f"    {part}, {rep['ordinary_measures'][part]} ordinary measures"] if left else []
        out += [f"      {n:20s}{100 * w['share']:3.0f} % of the differences between patients are left; repeatability {f(w['repeatability']).strip()}"
                f" (before: {f(w['repeatability_before']).strip()}); odds ratios under about {f(w['odds_ratio']).strip()} per SD will often be missed"
                for n, w in left.items()]  # fmt: skip
    out += ["    Little or unrepeatable rest: `not shown` is then likely even if loops matter", ""]
    q = rep["ordinary_repeatability"]
    out += ["  the first five of each part are the main measures; entropy and landscape are compared with them",
            "  repeatability of the ordinary measures, median (lowest quarter): "
            + ", ".join(f"{p} {f(v['median']).strip()} ({f(v['lowest_quarter']).strip()})" for p, v in q.items()),
            "    about 0.9: noise explains few false `adds`; about 0.7: many (docs, 3)"]  # fmt: skip
    if not rep["enough_patients_for_unique"]:
        out.append("  too few patients for `unique`: it is too high here")
    rest = [f"{n} {f(v['reliability']).strip()}" for n, v in rep["measures"].items() if n not in shown]
    out += ["  repeatability of the reported measures:"] + [f"    {', '.join(rest[i : i + 4])}" for i in range(0, len(rest), 4)]
    g = rep["loops_of_the_network"]
    out += ["", "  THE LONGEST COUPLING LOOP, share of patients (described only)",
            "    electrodes in it: " + ", ".join(f"{k}: {v}" for k, v in g["electrodes"].items() if v != "0 %")
            + f" (4 in {g['surrogates_with_4_electrodes']:.0%} of the surrogates)",
            "      4 is also what one pair of connected sources gives, without any ring"]  # fmt: skip
    out += [f"    {n}: above own surrogates {g[n]['above']}, below {g[n]['below']} (by chance about 5 % each)" for n in AGAINST_SURROGATES]
    from eegtda import exploratory

    return out + exploratory.table_blind(rep["exploratory"])


def run(cfg: Config, rules: dict) -> dict[str, Any]:
    ids = eligible_ids(cfg)
    rep = {"minutes": minutes_table(cfg, ids), **analyse(load(cfg, ids), rules)}
    f = Path(Paths.from_config(cfg).results) / "study" / "milestone1.json"
    with whole(f) as out:
        out.write(json.dumps(rep, indent=1, default=float).encode())
    return rep
