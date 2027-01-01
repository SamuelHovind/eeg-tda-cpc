"""Classical measures against topology, group by group. Description only, no p-values.

  python scripts/topology_steps.py --config configs/viking.yaml

Run it after the study and its CPC test. It reads what the study saved, calculates no loops again and
changes nothing in the study. Every group is tried alone and together with the classical measures:

  classical          the study's own lists: 31 for coupling, 51 for signal
  simple             mean coupling (also at four distances), the signal measures and the facts about the
                     recording; not clustering, modularity and the like (coupling only)
  building blocks    Betti-0, triangles, 4-cliques (coupling only): what the loops are made from (the
                     Euler identity ties the number of loops to them)
  loops              the five main measures of the part: number, longest, total, spread and place
  all topology       building blocks + loops (coupling only)

Model: the same kind as the study's "added value": proportional odds over the same CPC groups. Sex is in
every model. All measures are replaced by normal scores of their ranks; and all of them enter. AUROC for CPC 3-5
against 1-2 in patients not used to fit, the same splits for every model, 10 x 5 parts. The intervals
are 95 % patient bootstraps.

Not the same as the study: its "added value" takes one measure at a time and also gives the classical
model a curved prediction of that measure; here the five enter together. A gain here can therefore be a curved relation with the
classical measures, or the same thing measured more precisely. The study's verdicts stand.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

import numpy as np

# name -> groups in the model; S simple, K classical, B building blocks, L loops
MODELS = {"sex only": "", "classical": "K", "simple": "S", "simple + loops": "SL", "building blocks alone": "B", "loops alone": "L",
          "all topology alone": "BL", "classical + building blocks": "KB", "classical + loops": "KL",
          "classical + all topology": "KBL"}  # fmt: skip
GAINS = (  # (from, to, what a gain says)
    ("S", "SL", "loops add to simple measures"),
    ("K", "KBL", "all topology adds to classical"),
    ("K", "KB", "building blocks add to classical"),
    ("K", "KL", "loops add to classical"),
    ("KB", "KBL", "loops add to classical + building blocks"),
    ("B", "BL", "loops add to building blocks (no classical)"),
)


def ladder(y: np.ndarray, sex: np.ndarray, groups: dict[str, np.ndarray], seed: int, n_boot: int = 2000,
           n_repeats: int = 10) -> tuple[dict, dict]:  # fmt: skip
    """({model: (AUROC, low, high)}, {(from, to): (gain, low, high)}). y: 0, 1(, 2); groups: K, B, L."""
    from eegtda.stats.incremental import auroc, folds, interval, out_of_fold_risk, resample

    y, rng = np.asarray(y, int), np.random.default_rng(seed)
    splits = [folds(y, 5, rng) for _ in range(n_repeats)]
    use = {n: g for n, g in MODELS.items() if set(g) <= set(groups)}
    p = {g: out_of_fold_risk(y, np.hstack([sex, *(groups[k] for k in g)]), splits) for g in use.values()}
    bad = y >= 1
    boot = {g: np.empty(n_boot) for g in p}
    for b in range(n_boot):
        i = resample(bad, rng)
        for g, v in p.items():
            boot[g][b] = auroc(bad[i], v[i])
    est = {g: auroc(bad, v) for g, v in p.items()}
    return ({n: (est[g], *interval(boot[g])) for n, g in use.items()},
            {(a, b): (est[b] - est[a], *interval(boot[b] - boot[a])) for a, b, _ in GAINS if a in p and b in p})  # fmt: skip


def reading(gain: dict) -> str:
    """One careful sentence on the coupling part, from the intervals only."""
    up = {k: v[1] > 0 for k, v in gain.items()}
    if up[("KB", "KBL")]:
        return "The loops improve the prediction beyond the classical measures and their own building blocks."
    if up[("K", "KL")]:
        return ("The loops improve on the classical measures, but no gain is shown beyond Betti-0, triangles and "
                "4-cliques: say higher-order structure of the network, not loops specifically.")
    if up[("K", "KB")] or up[("K", "KBL")]:
        return "Higher-order structure of the network improves the prediction; for the loops themselves it is not shown."
    if up.get(("S", "SL")):
        return ("The loops improve on the simple measures, but not on clustering, modularity and the other network measures: "
                "they follow CPC, and ordinary network measures already hold it.")
    return "No gain is shown from topology. That does not prove that there is none."


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--min-group", type=int, default=20, help="smallest CPC group allowed (at least 5)")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap draws for the intervals")
    a = ap.parse_args(argv)

    from eegtda.cohort.metadata import eligible_ids, load_outcomes
    from eegtda.cpc_test import covariates, groups_of
    from eegtda.export import check, identifiers
    from eegtda.milestone1 import (
        BLOCKS,
        MAIN,
        ORDINARY,
        SIMPLE,
        _fill,
        load,
        near,
        ordinary,
        population,
        rank_normal,
        values,
    )
    from eegtda.paths import Paths
    from eegtda.study import _load, _rules, fingerprint

    cfg, rules = _load(a.config), _rules(a.config)
    paths = Paths.from_config(cfg)
    study, mg = paths.results / "study", max(5, a.min_group)
    if not (study / "cpc_test.json").exists():
        print("STOP: run the study and its CPC test (--cpc) first. This script uses CPC.")
        return 1
    if json.loads((study / "code.json").read_text(encoding="utf-8"))["started_with"] != fingerprint(a.config, cfg):
        print("STOP: the code or settings differ from those the study was run with")
        return 1

    # the patients the study judged, as far as their CPC is known
    cpc = load_outcomes(cfg).set_index("patient_id")["cpc"]
    analysed = population(load(cfg, eligible_ids(cfg)), rules)
    ps = [p for p in analysed if np.isfinite(cpc.get(p["id"], np.nan))]
    if not ps:
        print("STOP: no patients to analyse")
        return 1

    out = ["Classical measures and topology, group by group. Description only, no p-values.",
           "AUROC for CPC 3-5 against 1-2 in patients not used to fit (0.5 = chance), with 95 % interval.",
           "Sex is in every model."]  # fmt: skip
    table = [["part", "row", "name", "measures", "estimate", "low", "high"]]
    for part, main in MAIN.items():
        five = np.column_stack([values(ps, n) for n in main])
        who = [p for p, ok in zip(ps, np.isfinite(five).all(axis=1)) if ok]
        ids = [p["id"] for p in who]
        y, _ = groups_of(cpc.reindex(ids).to_numpy(float), mg)
        out += ["", part.upper()]
        if np.bincount(y, minlength=2).min() < mg:
            out.append(f"  not done: a CPC group has fewer than {mg} patients")
            continue
        g = {"K": rank_normal(ordinary(who, part == "signal")[0]),
             "L": rank_normal(five[np.isfinite(five).all(axis=1)])}  # fmt: skip
        if part == "coupling":
            g["S"] = g["K"][:, [ORDINARY.index(n) for n in SIMPLE]]
            g["B"] = rank_normal(_fill([[p[f"x_{b}"] for b in BLOCKS] for p in who]))
        size = {k: v.shape[1] for k, v in g.items()}
        auc, gain = ladder(y, covariates(cfg, ids)[0], g, cfg.project.seed, a.boot)
        out += [f"  {near(len(y), len(analysed))} patients; {size['K']} classical measures", "",
                f"  {'model':32s}{'measures':>9s}   AUROC"]  # fmt: skip
        for n, v in auc.items():
            m = sum(size[c] for c in MODELS[n])
            out.append(f"  {n:32s}{m:9d}   {v[0]:.2f} ({v[1]:.2f} to {v[2]:.2f})")
            table.append([part, "model", n, str(m), *(f"{x:.4f}" for x in v)])
        out += ["", f"  {'gain':46s} AUROC"]
        for s, t, words in GAINS:
            if (s, t) in gain:
                v = gain[(s, t)]
                out.append(f"  {words:46s} {v[0]:+.3f} ({v[1]:+.3f} to {v[2]:+.3f})")
                table.append([part, "gain", words, "", *(f"{x:.4f}" for x in v)])
        out += ["", "  " + (reading(gain) if part == "coupling" else
                "The loops improve on the classical measures." if gain[("K", "KL")][1] > 0 else
                "No gain is shown from the loops. That does not prove that there is none.")]  # fmt: skip
    out += ["", "A gain can also come from measuring the same thing more precisely, or from a curved relation. Read it",
            "with `unique` in the study. An interval that includes 0 means that no gain is shown."]  # fmt: skip

    check([*out, *(",".join(r) for r in table)], identifiers(cfg), "topology steps")
    dst = paths.results / "export" / "topology_steps"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "topology_steps.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    with open(dst / "topology_steps.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(table)
    print("\n".join(out))
    print(f"\nfor export (read it first): {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
