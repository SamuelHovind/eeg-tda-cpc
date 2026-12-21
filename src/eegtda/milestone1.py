"""Milestone 1: outcome-blind gates on the pooled patient network (2026-12-21).

Reads Stage 3's pn_* arrays and Stage 4's m1_* readouts; never reads outcomes. Run on the pilot
(development: all four candidates reported) and then on the replication set (every eligible patient
not in the pilot), where the same gates are checked for the candidate fixed in the rules.

  python -m eegtda.milestone1 --config CFG --subset pilot|replication|all [--out DIR]

Gates (configs/m1_rules.yaml):
  measurable   per patient: share of edges above the surrogates' per-edge 95th percentile (u) and
               below their 5th (l); a patient is flagged upper (lower) when u (l) exceeds the 95th
               threshold of the same share for surrogates scored against the others (rank
               thresholds, topology/m1.thresholds). Gate: share
               flagged upper minus share flagged lower >= min_excess.
  calibrated   edge level, data below the surrogates' 5th percentile (pooled), at most
               max_lower_tail. Only the lower tail of EDGES is a calibration check on real data:
               coupling raises dwPLI^2 (upper tail), and loops can legitimately fall below the
               null (spatially smooth coupling fills holes), so the readouts' own tails are signal,
               reported but not gated; the upper tail is checked in simulation
               (scripts/m1_calibration_sim.py).
  reliable     Spearman-Brown corrected correlation of the readout between the two halves of the
               windows, across patients, >= min_reliability.
  unique       share of the reliable variance not explained (10-fold cross-validated R^2) by
               mean dwPLI^2, triangle and 4-clique counts, log amplitude and suppression:
               1 - R2_cv / reliability >= min_unique.
  sensitive    a chordless ring of 4 (and 5, 6) random electrodes planted into each patient's
               network at k x the surrogate edge SD; detected when maxlog clears the surrogates'
               95th percentile. Gate: detection at strength_sd for 4-rings >= min_detection.
Reported: loop presence, signal-quality direction (readout vs edge reliability and amplitude),
theta and alpha separately, population (suppression below the cut).
Every count of 1-4 is masked in the written report (pilot/export.mask).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from eegtda.cohort.split import load_patient_ids
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.pilot.export import mask
from eegtda.pilot.redundancy import DENSITIES, clique_features
from eegtda.topology.graph_topology import ranking_input
from eegtda.topology.m1 import M1_RANKINGS, M1_READOUTS, plant_ring, summary, thresholds
from eegtda.utils.logging import get_logger

log = get_logger(__name__)
CANDIDATES = [f"{t}_{r}" for t in M1_RANKINGS for r in M1_READOUTS]


def load(cfg: Config, ids: list[str]) -> list[dict[str, Any]]:
    paths, out = Paths.from_config(cfg), []
    for pid in ids:
        c, t = paths.connectivity(pid), paths.topology(pid)
        if not (c.exists() and t.exists()):
            continue
        with np.load(c) as a, np.load(t) as b:
            if "pn_ta_z" not in a.files or not any(k.startswith("m1_") for k in b.files):
                continue
            d = {k: a[k] for k in a.files if k.startswith("pn_")}
            d.update({k: b[k] for k in b.files if k.startswith("m1_")})
        d["id"] = pid
        out.append(d)
    return out


def _share(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.mean(x)) if x.size else float("nan")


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


def readout(p: dict, cand: str, band: str = "ta", half: bool = False) -> Any:
    tag, r = cand.rsplit("_", 1)
    return p[f"m1_{band}_{tag}_{'half_' if half else ''}{r}"]


def sb(r: float) -> float:
    return 2 * r / (1 + r) if np.isfinite(r) and r > -1 else float("nan")


def reliability(ps: list[dict], cand: str) -> dict[str, float]:
    h = np.array([np.asarray(readout(p, cand, half=True), float) for p in ps])
    ok = np.isfinite(h).all(axis=1)
    if ok.sum() < 5 or np.std(h[ok, 0]) == 0 or np.std(h[ok, 1]) == 0:
        return {"split_half_r": float("nan"), "reliability": float("nan"), "n": int(ok.sum())}
    r = float(np.corrcoef(h[ok, 0], h[ok, 1])[0, 1])
    return {"split_half_r": r, "reliability": sb(r), "n": int(ok.sum())}


def comparators(p: dict, cand: str) -> np.ndarray:
    tag = cand.rsplit("_", 1)[0]
    ranking, dist = M1_RANKINGS[tag]
    f = clique_features(ranking_input(np.asarray(p["pn_ta_z"], float), ranking, dist))
    g = DENSITIES.size
    amp = float(p.get("pn_amplitude", np.nan))
    return np.array([float(np.mean(p["pn_ta_z"])), f[:g].mean(), f[g:2 * g].mean(),
                     np.log(amp) if amp > 0 else np.nan, float(p.get("pn_suppression", np.nan))])  # fmt: skip


def cv_r2(x: np.ndarray, y: np.ndarray, folds: int = 10, seed: int = 0) -> float:
    ok = np.isfinite(x).all(axis=1) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = y.size
    if n < 2 * folds or np.var(y) == 0:
        return float("nan")
    idx = np.random.default_rng(seed).permutation(n) % folds
    pred = np.empty(n)
    for k in range(folds):
        tr, te = idx != k, idx == k
        mu, sd = x[tr].mean(0), x[tr].std(0)
        sd[sd == 0] = 1.0
        a = np.column_stack([np.ones(tr.sum()), (x[tr] - mu) / sd])
        beta = np.linalg.lstsq(a, y[tr], rcond=None)[0]
        pred[te] = np.column_stack([np.ones(te.sum()), (x[te] - mu) / sd]) @ beta
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def planted(ps: list[dict], cand: str, sizes=(4, 5, 6), strengths=(2.0, 4.0, 6.0), seed: int = 0) -> dict:
    tag = cand.rsplit("_", 1)[0]
    ranking, dist = M1_RANKINGS[tag]
    rng = np.random.default_rng(seed)
    out: dict[str, dict] = {}
    for size in sizes:
        for k in strengths:
            hit = []
            for p in ps:
                s = np.asarray(p["pn_ta_surrogates"], float)
                q95 = float(thresholds(p[f"m1_ta_{tag}_surr_maxlog"])[0])
                nodes = rng.choice(19, size=size, replace=False).tolist()
                v = plant_ring(np.asarray(p["pn_ta_z"], float), nodes, k * float(s.std(axis=0).mean()))
                hit.append(summary(ranking_input(v, ranking, dist))[0] > q95)
            out[f"ring{size}_{k:g}sd"] = {"detection": _share(hit), "n": len(hit)}
    return out


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def analyse(ps: list[dict], rules: dict) -> dict[str, Any]:
    g = rules["gates"]
    pop = [p for p in ps if float(p.get("pn_suppression", 0.0)) < float(rules["population_suppression_max"])]
    rep: dict[str, Any] = {"n": len(ps), "n_population": len(pop), "n_suppressed_out": len(ps) - len(pop),
                           "n_mixed_days": int(sum(bool(p.get("pn_mixed_days", False)) for p in ps))}  # fmt: skip
    tails = [edge_tails(p) for p in pop]
    up, lo = _share([t["flag_up"] for t in tails]), _share([t["flag_lo"] for t in tails])
    lower_tail = _share([t["l"] for t in tails])
    rep["measurable"] = {"share_flag_upper": up, "share_flag_lower": lo, "excess": up - lo,
                         "pass": bool(up - lo >= g["min_excess"])}  # fmt: skip
    rep["calibrated"] = {"edge_lower_tail": lower_tail, "pass": bool(lower_tail <= g["max_lower_tail"])}
    for band in ("theta", "alpha"):
        bt = [edge_tails(p, band) for p in pop if f"pn_{band}_z" in p]
        if bt:
            rep[f"measurable_{band}"] = {"excess": _share([t["flag_up"] for t in bt]) - _share([t["flag_lo"] for t in bt]),
                                         "n": len(bt)}  # fmt: skip
    rel_edge = [sb(float(np.corrcoef(p["pn_ta_halves"])[0, 1])) for p in pop]
    cands = {}
    for c in CANDIDATES:
        y = np.array([float(readout(p, c)) for p in pop])
        rel = reliability(pop, c)
        r2 = cv_r2(np.array([comparators(p, c) for p in pop]), y)
        uniq = 1 - r2 / rel["reliability"] if rel["reliability"] and rel["reliability"] > 0 else float("nan")
        tag = c.rsplit("_", 1)[0]
        cands[c] = {
            "mean": float(np.nanmean(y)), "sd": float(np.nanstd(y)),
            "loop_presence": _share([float(p[f"m1_ta_{tag}_p_upper"]) <= 0.05 for p in pop]),
            "fewer_loops_than_null": _share([float(p[f"m1_ta_{tag}_p_lower"]) <= 0.05 for p in pop]),
            **rel, "cv_r2_comparators": r2, "unique": uniq,
            "rho_edge_reliability": spearman(y, rel_edge),
            "rho_log_amplitude": spearman(y, [np.log(float(p.get("pn_amplitude", np.nan))) for p in pop]),
            "bands": {b: spearman(y, [float(readout(p, c, b)) for p in pop]) for b in ("theta", "alpha")},
            "planted": planted(pop, c, seed=int(rules.get("seed", 0))),
        }  # fmt: skip
        pl = cands[c]["planted"].get(f"ring4_{g['strength_sd']:g}sd", {}).get("detection", float("nan"))
        cands[c]["gates"] = {"reliable": bool(rel["reliability"] >= g["min_reliability"]),
                             "unique": bool(uniq >= g["min_unique"]),
                             "sensitive": bool(pl >= g["min_detection"])}  # fmt: skip
        cands[c]["pass"] = bool(rep["measurable"]["pass"] and rep["calibrated"]["pass"]
                                and all(cands[c]["gates"].values()))  # fmt: skip
    rep["candidates"] = cands
    fixed = rules.get("primary_candidate")
    rep["primary_candidate"] = fixed
    rep["aim1_pass"] = bool(cands[fixed]["pass"]) if fixed in cands else None
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eegtda.milestone1")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--rules", default=None, help="default: configs/m1_rules.yaml next to the config")
    ap.add_argument("--subset", default="pilot", choices=["pilot", "replication", "all"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    cfg = Config.load(a.config, allow_proposed=True)
    rules_f = Path(a.rules) if a.rules else Path(a.config).parent / "m1_rules.yaml"
    rules = yaml.safe_load(rules_f.read_text(encoding="utf-8"))
    if a.subset == "replication":
        pilot = set(load_patient_ids(cfg, "pilot"))
        ids = [i for i in load_patient_ids(cfg, "all") if i not in pilot]
    else:
        ids = load_patient_ids(cfg, a.subset)
    ps = load(cfg, ids)
    log.info("Milestone 1 on %d of %d %s patients with a pooled network", len(ps), len(ids), a.subset)
    rep = {"subset": a.subset, "rules_version": rules.get("version"), "n_listed": len(ids), **analyse(ps, rules)}
    out = Path(a.out) if a.out else Paths.from_config(cfg).results / "milestone1"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"m1_report_{a.subset}.json"
    f.write_text(json.dumps(mask(rep), indent=1, default=float), encoding="utf-8")
    m, cal = rep["measurable"], rep["calibrated"]
    print(f"Milestone 1, {a.subset}: {rep['n_population']} patients in the population")
    print(f"  measurable: excess {m['excess']:+.2f} -> {'pass' if m['pass'] else 'FAIL'}; "
          f"calibrated: edge lower tail {cal['edge_lower_tail']:.3f} -> {'pass' if cal['pass'] else 'FAIL'}")  # fmt: skip
    for c, v in rep["candidates"].items():
        det = v["planted"].get(f"ring4_{rules['gates']['strength_sd']:g}sd", {}).get("detection", float("nan"))
        print(f"  {c:22s} reliability {v['reliability']:.2f}  unique {v['unique']:.2f}  "
              f"4-ring detection {det:.0%}  loops {v['loop_presence']:.0%}  -> {'PASS' if v['pass'] else 'fail'}")  # fmt: skip
    print(f"report: {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
