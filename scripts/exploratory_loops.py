"""Two exploratory questions beside the study, answered from the files that the finished run of version 1.1.4 saved. No new run is needed.

  delta     do the coupling loops at 1-3.75 Hz add to the ordinary measures, ordinary delta network measures included?
  signal10  does the longest signal loop add to the ordinary measures when it is made from 10 s pieces with a delay up to 0.48 s
            (the study: 5 s and 0.24 s), which suits slow EEG better?

  python scripts/exploratory_loops.py --config configs/viking.yaml --jobs 4       1. before --cpc: calculates, reads no CPC
  python -m eegtda.study --config configs/viking.yaml --cpc                       2. the study's own test
  python scripts/exploratory_loops.py --config configs/viking.yaml --cpc          3. these two tests

Put it in scripts/, NOT in src/: a changed file in src/ makes the program refuse the finished output folder.
It cannot change the verdict of the study. Step 1 can be stopped and started again; finished patients are kept in
data/processed/signal10/ (per patient, stays on the secure side). Read the printed text before it leaves the secure side.

Fixed on 29 December 2026, before any CPC result:
  measures      coupling_longest_delta as Stage 4 saved it; signal_longest from 10 s pieces, otherwise calculated as in the study
  patients      as in the study (suppressed under half of the time); at least 60 s of clean signal per half, as in the study
  adjusted for  sex, electrode layout, and the ordinary measures of the part (31 coupling, 51 signal), with their curved prediction of the
                measure. For delta also ten measures of the delta network (EXTRA) and the main coupling loop
  test          as in the study: proportional odds, likelihood ratio, permutation within strata. Two tests, corrected with Holm
  reading       corrected p <= 0.05: "may add (exploratory)"; otherwise "not shown". No test if the whole repeatability interval is under 0.5
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXTRA = ("clustering", "modularity", "efficiency", "fiedler", "link_spread", "strength_spread",
         "coupling_nearest", "coupling_near", "coupling_far", "coupling_farthest")  # of the delta network
DELTA = "coupling_longest_delta"
PIECE, LONGEST_DELAY, MIN_PIECES = 1280, 62, 6  # samples at 128 Hz; pieces per half
TITLE = {"delta": "DELTA COUPLING LOOPS (1-3.75 Hz)", "signal10": "SIGNAL LOOPS FROM 10 s PIECES"}


# ---- 10 s pieces ------------------------------------------------------------------------------------
def join(x, half, masks, sub_starts, sub_len, window, short=640):
    """(S, C, 1280) 10 s pieces and their halves, from the clean 5 s pieces x that Stage 3 saved in order. masks: the clean 2 s pieces
    of each chosen minute, which say where every 5 s piece lay. Two neighbours are joined when they start at 0, 10, 20 ... s;
    that is the same as cutting 10 s pieces that touch only clean 2 s pieces."""
    out, h, at = [], [], 0
    for clean in masks:
        here = {}
        for a in range(0, window - short + 1, short):
            touch = (sub_starts < a + short) & (sub_starts + sub_len > a)
            if touch.any() and clean[touch].all():
                here[a] = at
                at += 1
        for a in range(0, window - 2 * short + 1, 2 * short):
            if a in here and a + short in here:
                i, j = here[a], here[a + short]
                out.append(np.concatenate([x[i], x[j]], axis=1))
                h.append(half[i])
    if at != len(x):
        raise RuntimeError("the saved pieces do not fit the table of minutes")
    return np.array(out).reshape(-1, x.shape[1], 2 * short), np.array(h, int)


def longest10(x, half, rng, dim, n_points, n_segments, n_surrogates):
    """(2,) longest loop minus surrogates per half, and the share of electrodes at the longest delay. The steps of one_electrode.py."""
    from eegtda.topology import delay, one_electrode as one

    out, limit = np.full(2, np.nan), []
    if min((half == i).sum() for i in range(2)) < MIN_PIECES:
        return out, np.nan
    j = one.NAMES.index("longest")
    for i in range(2):
        seg = delay.standardise(x[half == i])
        lag = [delay.embedding_delay(seg[:, [e]], longest=LONGEST_DELAY) for e in range(seg.shape[1])]
        limit += [v >= LONGEST_DELAY for v in lag]
        v = []
        for w in seg[np.unique(np.rint(np.linspace(0, len(seg) - 1, min(n_segments, len(seg)))).astype(int))]:
            for e, t in enumerate(lag):
                y = one.end_match(w[e], w.shape[1] // 5)[None]
                s = [one.cloud(delay.distances(delay.surrogate(y, rng), t, dim, n_points))[j] for _ in range(n_surrogates)]
                v.append(one.cloud(delay.distances(y, t, dim, n_points))[j] - np.mean(s))
        out[i] = np.mean(v)
    return out, float(np.mean(limit))


def one_patient(cfg, pid, dst, stamp):
    """Calculates and saves one patient; "ok", "kept" or "failed (...)"."""
    import pandas as pd

    from eegtda.paths import Paths
    from eegtda.utils.files import save_npz
    from eegtda.utils.outcome_guard import outcome_blind
    from eegtda.utils.seeds import make_rng
    from eegtda.windows.subepochs import str_to_mask, subepoch_plan

    try:
        if dst.exists():
            with np.load(dst) as f:
                if str(f["stamp"]) == stamp:
                    return "kept"
        with outcome_blind():
            paths, d, n = Paths.from_config(cfg), cfg.delay, int(round(cfg.windows.length_s * 128))
            with np.load(paths.connectivity(pid)) as c:
                x, half, ids = c["dl_x"].astype(float), c["dl_half"], c["pn_window_id"]
            table = pd.read_parquet(paths.windows(pid)).set_index("window_id")
            plan = subepoch_plan(cfg, n, 128.0)
            y, h = join(x, half, [str_to_mask(str(table.loc[i, "clean_mask"])) for i in ids], plan.starts, plan.n_seg, n)
            v, limit = longest10(y, h, make_rng(cfg.project.seed, "signal10", pid), d.dim, d.one_electrode_points,
                                 d.one_electrode_segments, d.one_electrode_surrogates)
        save_npz(dst, {"stamp": np.array(stamp), "half": v, "limit": np.array(limit)})
        return "ok"
    except Exception as e:  # one patient must not stop the rest; the type holds no ID
        return f"failed ({type(e).__name__})"


# ---- what is tested and adjusted for ----------------------------------------------------------------
def delta_network(z):
    """EXTRA of one delta network, with the study's own functions."""
    from eegtda.benchmarks.graph_measures import clustering_coefficient, fiedler_value, global_efficiency, modularity, weight_spread, weights
    from eegtda.topology.graph_topology import DISTANCE_QUARTILE

    z = np.asarray(z, dtype=float)
    w = weights(z)
    m = float(w.sum() / (len(w) * (len(w) - 1)))
    return [clustering_coefficient(w), modularity(w), global_efficiency(w) / m if m > 0 else 0.0, fiedler_value(w), *weight_spread(z),
            *(float(z[DISTANCE_QUARTILE == q].mean()) for q in range(4))]


def prepare(part, pop):
    """(patients with the measure, their values, halves (n, 2), other measures)."""
    from eegtda import milestone1 as m

    if part == "delta":
        k = m.MEASURES[DELTA]
        ps = [p for p in pop if "pn_delta_z" in p and np.isfinite(m._f(p, k)) and np.isfinite(p.get(f"{k}_half", np.nan)).all()]
        if not ps:
            return [], *[np.empty(0)] * 3
        x = np.hstack([m.ordinary(ps)[0], m._fill([delta_network(p["pn_delta_z"]) for p in ps]), m._fill(m.values(ps, m.MAIN["coupling"])[:, None])])
        return ps, m.values(ps, DELTA), np.array([p[f"{k}_half"] for p in ps], float), x
    ps = [p for p in pop if np.isfinite(p.get("signal10", np.nan)).all()]
    if not ps:
        return [], *[np.empty(0)] * 3
    h = np.array([p["signal10"] for p in ps], float)
    return ps, h.mean(axis=1), h, m.ordinary(ps, signal=True)[0]


def blind(part, pop, rules):
    """(lines of text, whether it is tested). Reads no CPC."""
    from eegtda import milestone1 as m

    ps, y, h, x = prepare(part, pop)
    if len(ps) < 100:
        return ["NO TEST: too few patients"], False
    r, left = m.reliability(h), m.left_over(y, h, x)
    out = [f"patients: {m.near(len(ps), len(pop))}"]
    if part == "delta":
        t = [m.edge_tails(p, "delta") for p in ps]
        out.append(f"patients with delta links above their surrogates {np.mean([v['flag_up'] for v in t]):.0%}, below {np.mean([v['flag_lo'] for v in t]):.0%}")
    else:
        out.append(f"electrodes at the longest delay: {np.mean([p['signal10_limit'] for p in ps]):.0%}; rank correlation with the main measure "
                   f"{m.spearman(y, m.values(ps, m.MAIN['signal'])):.2f}")
    go = bool(r["reliability_ci"][1] >= rules["gates"]["min_reliability"])
    return out + [f"repeatability {r['reliability']:.2f} ({r['reliability_ci'][0]:.2f} to {r['reliability_ci'][1]:.2f})",
                  f"left after {x.shape[1]} other measures: {left['share']:.0%} of the differences between patients, repeatability {left['repeatability']:.2f}",
                  f"odds ratios under about {left['odds_ratio'] ** 1.3:.2f} per SD will often be missed",
                  "goes on to the test" if go else "NO TEST: not repeatable enough"], go


def test(part, cfg, rules, pop, cpc):
    """added_value of the study, or None when a CPC group is too small."""
    from eegtda import milestone1 as m
    from eegtda.cpc_test import covariates, groups_of
    from eegtda.stats.incremental import added_value
    from eegtda.utils.seeds import make_rng

    ps, v, _, other = prepare(part, [p for p in pop if np.isfinite(cpc.get(p["id"], np.nan))])
    r, st = rules["cpc_test"], cfg.stats
    y, names = groups_of(np.array([cpc[p["id"]] for p in ps], float), int(r["min_group"]))
    if np.bincount(y, minlength=len(names)).min() < int(r["min_group"]):
        return None
    x, comp = m.rank_normal(v[:, None])[:, 0], m.rank_normal(other)
    z, strata = covariates(cfg, [p["id"] for p in ps])
    return added_value(y, np.hstack([z, m.curved_prediction(x, comp), comp]), x, strata, make_rng(cfg.project.seed, "exploratory", part),
                       int(r["n_permutations"]), st.n_bootstrap, st.n_splits, st.n_repeats)


def result(a, p, alpha):
    """Text of one test; p: corrected."""
    if a is None:
        return ["NOT TESTED: a CPC group is too small"]
    if not a["fit_ok"]:
        return ["NOT SHOWN (the model could not be fitted)"]
    c, g = a["odds_ratio_ci"], a["auroc_gain"]
    return ["MAY ADD to ordinary measures (exploratory; needs new patients to confirm)" if p <= alpha else
            "NOT SHOWN to add. This does not prove that there is nothing",
            f"p = {a['p']:.3f}, corrected for two tests {p:.3f}; odds ratio per SD {a['odds_ratio_per_sd']:.2f} ({c[0]:.2f} to {c[1]:.2f}), above 1 = higher with worse outcome",
            f"AUROC {a['auroc_ordinary']:.2f} without, {a['auroc_with_measure']:.2f} with: gain {g['estimate']:+.3f} ({g['ci'][0]:+.3f} to {g['ci'][1]:+.3f})"]


def holm(p):
    """{name: p} -> corrected."""
    out, top = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        out[k] = top = max(top, min(1.0, (len(p) - i) * p[k]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/viking.yaml")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--cpc", action="store_true", help="the two tests; only after the CPC test of the study")
    a = ap.parse_args(argv)
    from collections import Counter

    from joblib import Parallel, delayed

    from eegtda import milestone1 as m
    from eegtda.cohort.metadata import eligible_ids, load_outcomes
    from eegtda.paths import Paths
    from eegtda.study import _load, _rules, fingerprint
    from eegtda.utils.outcome_guard import outcome_blind
    from eegtda.utils.progress import Progress

    cfg, rules = _load(a.config), _rules(a.config)
    paths = Paths.from_config(cfg)
    study, lock = paths.results / "study", paths.results / "study" / "cpc_test.lock.json"
    if not (study / "milestone1.json").exists():
        print("STOP: part 1 of the study is not finished.")
        return 1
    version = fingerprint(a.config, cfg)
    if json.loads((study / "code.json").read_text(encoding="utf-8"))["started_with"] != version:
        print("STOP: the code or settings differ from those the study was run with. Is this script in scripts/ and not in src/?")
        return 1
    if a.cpc and not (lock.exists() and json.loads(lock.read_text(encoding="utf-8")).get("completed")):
        print("STOP: run the CPC test of the study first (python -m eegtda.study --cpc). This one comes after it.")
        return 1
    with outcome_blind():
        pop = m.population(m.load(cfg, eligible_ids(cfg)), rules)
        folder, stamp = paths.processed / "signal10", f"{version} {cfg.analysis_minutes} v1"
        folder.mkdir(parents=True, exist_ok=True)
        files = {p["id"]: folder / paths.topology(p["id"]).name for p in pop}
        if a.cpc and not all(f.exists() for f in files.values()):
            print("STOP: give the command without --cpc first; the 10 s pieces are not calculated for every patient.")
            return 1
        with Progress("Loops of 10 s pieces", len(files), lambda: sum(f.exists() for f in files.values())):
            res = Counter(Parallel(n_jobs=a.jobs)(delayed(one_patient)(cfg, i, f, stamp) for i, f in files.items()))
        bad = {k: v for k, v in res.items() if k.startswith("failed")}
        if bad:
            print("STOP: some patients failed: " + ", ".join(f"{k} {'<5' if v < 5 else v}" for k, v in bad.items()))
            return 1
        for p in pop:
            with np.load(files[p["id"]]) as f:
                p["signal10"], p["signal10_limit"] = f["half"], float(f["limit"])
        text = {k: blind(k, pop, rules) for k in TITLE}
    tested = {}
    if a.cpc:
        cpc = load_outcomes(cfg).set_index("patient_id")["cpc"]
        tested = {k: test(k, cfg, rules, pop, cpc) for k, (_, go) in text.items() if go}
        p = holm({k: v["p"] if v else 1.0 for k, v in tested.items()})
    print("EXPLORATORY LOOPS, beside the study; they cannot change its verdict")
    for k, title in TITLE.items():
        print(f"\n{title}\n  " + "\n  ".join(text[k][0] + (result(tested[k], p[k], cfg.stats.alpha) if k in tested else [])))
    if a.cpc:
        print("\nA pair of connected sources can give the same coupling loop as a ring. Bursts, discharges and artifacts can also change signal loops.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
