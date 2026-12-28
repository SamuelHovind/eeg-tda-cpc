"""Head map: the signal part per electrode, region and hemisphere. Description only, no p-values.

  python scripts/head_map.py --config configs/viking.yaml --jobs 4              all patients
  python scripts/head_map.py --config configs/viking.yaml --jobs 4 --limit 20   small test
  python scripts/head_map.py --draw head_map.csv                                draw the figure again

The study averages the loop measures over the 19 electrodes and saves only the mean. This script
repeats exactly that calculation (same code, same settings, same random numbers) from the segments
that Stage 3 saved, and keeps the 19 values. For every patient their mean must equal what the study
saved; a patient for whom it does not is left out and counted.

It reads the output of the study and changes nothing in it. Order:
  Stage 4 finished     the calculation can run (it shows no results)
  study finished       the map of all patients together is written
  --cpc done           the maps per CPC group are written as well
Finished patients are kept in data/processed/head_map/, so it can be stopped and started again.
Those files are per patient and stay on the secure side. Only results/export/head_map/ may leave.

--draw needs only numpy and matplotlib, so the figure can also be drawn outside from the CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ELECTRODES = ("Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
              "P7", "P3", "Pz", "P4", "P8", "O1", "O2")  # fmt: skip
XY = np.array([(-0.30, 0.95), (0.30, 0.95), (-0.80, 0.60), (-0.40, 0.50), (0.00, 0.45), (0.40, 0.50),
               (0.80, 0.60), (-1.00, 0.00), (-0.50, 0.00), (0.00, 0.00), (0.50, 0.00), (1.00, 0.00),
               (-0.80, -0.60), (-0.40, -0.50), (0.00, -0.45), (0.40, -0.50), (0.80, -0.60), (-0.30, -0.95),
               (0.30, -0.95)])  # fmt: skip  # same positions as the study
REGIONS = {"front": ("Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"), "centre": ("C3", "Cz", "C4"),
           "sides": ("T7", "T8", "P7", "P8"), "back": ("P3", "Pz", "P4", "O1", "O2")}  # fmt: skip
LEFT = ("Fp1", "F7", "F3", "T7", "C3", "P7", "P3", "O1")
RIGHT = ("Fp2", "F8", "F4", "T8", "C4", "P8", "P4", "O2")
JUDGED = {"total": "Total persistence", "entropy": "Persistent entropy"}  # shown; the CSV has all measures


# ---- one patient ------------------------------------------------------------------------------------
def per_electrode(conn: dict, args: tuple, rng) -> tuple[dict, dict]:
    """(what the study's own function returns, {"excess", "raw"}: (2 halves, 19, measures)). The study's
    function is run as it is; its result for every single cloud is noted on the way, in its fixed order:
    half, segment, electrode, then the data cloud and its surrogates."""
    from eegtda.topology import one_electrode as one

    k, seen, original = len(one.NAMES), [], one.cloud

    def noted(d):
        r = original(d)
        seen.append(r[:k])
        return r

    one.cloud = noted
    try:
        out = one.patient_readouts(conn, rng, *args)
    finally:
        one.cloud = original
    if not seen:
        return out, {}
    c, per, at = conn["dl_x"].shape[1], 1 + args[3], 0
    excess, raw = np.empty((2, 2, c, k))
    for i, used in enumerate(np.asarray(out["e1_n_half"], int)):
        x = np.array(seen[at : at + used * c * per]).reshape(used, c, per, k).mean(axis=0)
        at += used * c * per
        raw[i], excess[i] = x[:, 0], x[:, 0] - x[:, 1:].mean(axis=1)
    if at != len(seen):
        raise RuntimeError("unexpected number of clouds")
    return out, {"excess": excess, "raw": raw}


def one_patient(cfg, pid: str, dst: Path, stamp: str) -> str:
    """Calculates and saves one patient. Returns "ok", "kept", "no signal part", "differs" or "failed"."""
    from eegtda.paths import Paths
    from eegtda.topology.one_electrode import NAMES
    from eegtda.utils.seeds import make_rng

    try:
        paths, d = Paths.from_config(cfg), cfg.delay
        args = (d.dim, d.one_electrode_points, d.one_electrode_segments, d.one_electrode_surrogates, d.min_segments)
        with np.load(paths.topology(pid)) as t:
            saved = {k: t[k] for k in t.files if k.startswith("e1_")}
        if not np.isfinite(saved.get("e1_total", np.nan)):
            return "no signal part"
        if dst.exists():
            with np.load(dst) as f:
                if str(f["stamp"]) == stamp:
                    return "kept"
        with np.load(paths.connectivity(pid)) as c:
            conn = {k: c[k] for k in ("dl_x", "dl_half")}
        _, v = per_electrode(conn, args, make_rng(cfg.project.seed, "stage4", pid, "one_electrode"))
        if not v:
            return "no signal part"
        for tag, x in (("", v["excess"]), ("_raw", v["raw"])):
            study = np.array([saved[f"e1_{m}{tag}_half"] for m in NAMES]).T
            if not np.allclose(x.mean(axis=1), study, rtol=1e-6, atol=1e-8):
                return "differs"
        tmp = dst.with_name(dst.stem + ".part.npz")
        np.savez_compressed(tmp, stamp=np.array(stamp), **v)
        os.replace(tmp, dst)
        return "ok"
    except Exception as e:  # one patient must not stop the rest; the type says enough and holds no ID
        return f"failed ({type(e).__name__})"


# ---- groups -----------------------------------------------------------------------------------------
def places() -> list[tuple[str, str, np.ndarray]]:
    """(kind, name, weights over the 19 electrodes)."""
    def w(names):
        v = np.array([e in names for e in ELECTRODES], float)
        return v / v.sum()

    return [("whole head", "all 19", w(ELECTRODES)), *(("region", k, w(v)) for k, v in REGIONS.items()),
            ("hemisphere", "left", w(LEFT)), ("hemisphere", "right", w(RIGHT)),
            ("hemisphere", "left minus right", w(LEFT) - w(RIGHT)),
            *(("electrode", e, w((e,))) for e in ELECTRODES)]  # fmt: skip


def rows(excess: np.ndarray, names: tuple, groups: tuple, y: np.ndarray | None, sex: np.ndarray | None,
         min_group: int, n_boot: int, seed: int) -> list[dict]:  # fmt: skip
    """One line per measure and place. excess: (patients, 2 halves, 19, measures); y: number of the group, or nan."""
    from eegtda.cpc_test import describe
    from eegtda.milestone1 import reliability

    out = []
    q = lambda v: dict(zip(("median", "q25", "q75"), np.percentile(v, [50, 25, 75])))  # noqa: E731
    for j, m in enumerate(names):
        for kind, place, w in places():
            h = excess[..., j] @ w
            x = h.mean(axis=1)
            r = {"measure": m, "kind": kind, "place": place, "n": len(x),
                 "reliability": reliability(h, 2)["reliability"] if len(x) >= 20 else float("nan")}
            r.update(q(x))
            if y is not None:
                ok = np.isfinite(y)
                rng = np.random.default_rng([seed, j])  # the same patients are drawn for every place
                g = y[ok].astype(int)
                d = describe(x[ok], g, sex[ok], groups, np.bincount(g, minlength=len(groups)), min_group, n_boot, rng)
                small = any(isinstance(v["n"], str) or v["n"] < 5 for v in d["groups"].values())
                for name, v in d["groups"].items():
                    r[f"{name} n"] = "" if small else v["n"]  # one small group could be worked out from the others
                    if "q25_q50_q75" in v:
                        r.update(zip((f"{name} q25", f"{name} median", f"{name} q75"), v["q25_q50_q75"]))
                if "auroc_alone" in d:
                    r.update(zip(("trend_sd_per_step", "trend_low", "trend_high", "auroc", "auroc_low", "auroc_high"),
                                 (d["sd_per_group_step"], *d["sd_per_group_step_ci"], d["auroc_alone"], *d["auroc_alone_ci"])))
            out.append(r)
    return out


def text(rs: list[dict], n: int | str, state: str, groups: tuple) -> list[str]:
    """Regions and hemispheres as plain lines; the single electrodes are in the CSV and the figure."""
    def f(r, k): return f"{r[k]:7.2f}" if isinstance(r.get(k), float) else "      -"  # noqa: E704

    out = ["Signal part by place on the head: data minus linear surrogates, 0 = like a steady linear signal",
           "Description only. Many places are shown and no correction is made: an interval without 0 is not a test.",
           f"{n} patients. {state}"]  # fmt: skip
    for m, label in JUDGED.items():
        out += ["", label, f"  {'place':18s}{'repeatable':>11s}{'all':>8s}" + ("".join(f"{g:>9s}" for g in groups)
                + "   trend (SD per step)" if groups else "")]  # fmt: skip
        for r in rs:
            if r["measure"] == m and r["kind"] != "electrode":
                s = f"  {r['place']:18s}{f(r, 'reliability'):>11s}{f(r, 'median'):>8s}"
                if groups:
                    s += "".join(f"{f(r, g + ' median'):>9s}" for g in groups)
                    s += f"  {f(r, 'trend_sd_per_step')} ({f(r, 'trend_low').strip()} to {f(r, 'trend_high').strip()})"
                out.append(s)
    return out


# ---- figure -----------------------------------------------------------------------------------------
def draw(src: Path, dst: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "font.family": "sans-serif"})
    with open(src, newline="", encoding="utf-8") as fh:
        rs = [r for r in csv.DictReader(fh) if r["kind"] == "electrode" and r["measure"] in JUDGED]
    num = lambda s: float(s) if s not in ("", "<5") else np.nan  # noqa: E731
    get = lambda m, col: np.array([num(next(r.get(col, "") for r in rs if r["measure"] == m and r["place"] == e))  # noqa: E731
                                   for e in ELECTRODES])  # fmt: skip
    groups = [c[: -len(" median")] for c in rs[0] if c.startswith("CPC") and c.endswith(" median")]
    cols = [(g, f"{g} median") for g in groups if np.isfinite(get("total", f"{g} median")).any()]
    trend = np.isfinite(get("total", "trend_sd_per_step")).any()
    cols = cols or [("All patients", "median")]
    nc = len(cols) + trend
    # one scale for both trends: with its own scale, chance in one measure would look like an effect
    step = max(0.2, *(np.nanmax(np.abs(get(m, "trend_sd_per_step"))) for m in JUDGED)) if trend else None
    fig, axs = plt.subplots(len(JUDGED), nc, figsize=(max(3.6, 1.75 * nc + 0.5), 3.8), squeeze=False, layout="constrained")
    for i, (m, label) in enumerate(JUDGED.items()):
        rel = get(m, "reliability")
        blocks = [(cols, "Median, data\nminus surrogates", 0)]
        if trend:
            blocks.append(([("Trend", "trend_sd_per_step")], "SD per CPC step (+ = higher\nwith worse outcome)", len(cols)))
        for block, unit, first in blocks:
            v = [get(m, c) for _, c in block]
            top = (np.nanmax(np.abs(v)) or 1.0) if first == 0 else step
            norm = TwoSlopeNorm(0, -top, top)
            for j, ((title, _), x) in enumerate(zip(block, v)):
                ax = axs[i, first + j]
                a = np.linspace(0, 2 * np.pi, 200)
                ax.plot(1.22 * np.cos(a), 1.22 * np.sin(a), color="0.45", lw=0.8)
                ax.plot([-0.12, 0, 0.12], [1.21, 1.36, 1.21], color="0.45", lw=0.8)
                s = ax.scatter(*XY.T, c=x, cmap="PuOr", norm=norm, s=np.where(rel < 0.5, 60, 170),
                               edgecolors="0.25", linewidths=0.6)  # fmt: skip
                ax.set(xlim=(-1.35, 1.35), ylim=(-1.35, 1.45), aspect="equal")
                ax.axis("off")
                if i == 0:
                    ax.set_title(title)
                if first + j == 0:
                    ax.text(-0.06, 0.5, label, transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=9)
            fig.colorbar(s, ax=list(axs[i, first : first + len(block)]), shrink=0.7, aspect=18, pad=0.02).set_label(
                unit, fontsize=7)  # fmt: skip
    fig.supxlabel("Nose at the top, left on the left. Small circles: not repeatable (reliability below 0.5). No p-values.",
                  fontsize=7)  # fmt: skip
    fig.savefig(dst, dpi=300)
    plt.close(fig)


# ---- main -------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--limit", type=int, help="only this many patients, for a test")
    ap.add_argument("--min-group", type=int, default=20, help="smallest CPC group shown (at least 5)")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap draws for the intervals")
    ap.add_argument("--draw", type=Path, metavar="CSV", help="only draw the figure from this file")
    a = ap.parse_args(argv)
    if a.draw:
        dst = a.draw.with_suffix(".png")
        draw(a.draw, dst)
        print(f"figure: {dst}")
        return 0
    if not a.config:
        ap.error("--config is needed")

    from collections import Counter

    from joblib import Parallel, delayed

    from eegtda.cohort.metadata import eligible_ids
    from eegtda.export import check, identifiers
    from eegtda.milestone1 import near
    from eegtda.paths import Paths
    from eegtda.schemas import CHANNELS_1020
    from eegtda.study import _load, _rules, fingerprint
    from eegtda.topology.one_electrode import NAMES
    from eegtda.utils.progress import Progress

    if tuple(CHANNELS_1020) != ELECTRODES:
        print("STOP: the electrode order of the program differs from this script")
        return 1
    cfg, rules = _load(a.config), _rules(a.config)
    paths = Paths.from_config(cfg)
    study = paths.results / "study"
    if not (study / "code.json").exists():
        print("STOP: run the study first (python -m eegtda.study --config ...)")
        return 1
    version = fingerprint(a.config, cfg)
    if json.loads((study / "code.json").read_text(encoding="utf-8"))["started_with"] != version:
        print("STOP: the code or settings differ from those the study was run with")
        return 1

    # 1. calculate (no result is shown)
    ids = [i for i in eligible_ids(cfg) if paths.topology(i).exists() and paths.connectivity(i).exists()]
    if a.limit and a.limit < len(ids):
        ids = [ids[k] for k in np.unique(np.linspace(0, len(ids) - 1, a.limit).astype(int))]
    if not ids:
        print("STOP: no patient has finished Stage 4 yet")
        return 1
    folder = paths.processed / "head_map"
    folder.mkdir(parents=True, exist_ok=True)
    files = {i: folder / paths.topology(i).name for i in ids}
    with Progress("Loops per electrode", len(ids), lambda: sum(f.exists() for f in files.values())):
        res = Parallel(n_jobs=a.jobs)(delayed(one_patient)(cfg, i, f, f"{version} {cfg.analysis_minutes}") for i, f in files.items())
    n = Counter(res)
    good = [i for i, r in zip(ids, res) if r in ("ok", "kept")]
    show = lambda k: "<5" if 0 < k < 5 else str(k)  # noqa: E731
    print(f"{near(len(good), len(ids))} of {len(ids)} patients: the mean of the 19 electrodes equals the study's own result")
    for k, v in n.items():
        if k not in ("ok", "kept"):
            print(f"  left out: {show(v)} {k}")
    if n["differs"]:
        print("  'differs' should not happen. Do not use the result before the reason is found.")
    if not (study / "milestone1.json").exists():
        print("The study has not finished, so no result is shown. Give the same command again afterwards.")
        return 0

    # 2. the patients the study judged
    keep, excess = [], []
    for i in good:
        with np.load(paths.connectivity(i)) as c:
            calm = float(c["pn_suppression"]) < float(rules["population_suppression_max"])
        if calm:
            with np.load(files[i]) as f:
                excess.append(f["excess"])
            keep.append(i)
    if len(keep) < 5:
        print("Fewer than 5 patients left: nothing is written")
        return 0
    y = sex = None
    groups: tuple = ()
    mg = max(5, a.min_group)
    state = "The CPC test has not been run, so nothing is shown per CPC group."
    if (study / "cpc_test.json").exists():
        from eegtda.cohort.metadata import load_outcomes
        from eegtda.cpc_test import covariates, groups_of

        cpc = load_outcomes(cfg).set_index("patient_id")["cpc"].reindex(keep).to_numpy(float)
        y, ok = np.full(len(keep), np.nan), np.isfinite(cpc)
        y[ok], groups = groups_of(cpc[ok], mg)
        sex = covariates(cfg, keep)[0]
        state = f"CPC groups under {mg} patients are not shown; the trend (adjusted for sex) needs all of them."
    rs = rows(np.array(excess), NAMES, groups, y, sex, mg, a.boot, cfg.project.seed)

    # 3. write
    out = paths.results / "export" / ("head_map_test" if a.limit else "head_map")
    out.mkdir(parents=True, exist_ok=True)
    cell = lambda k, v: "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (  # noqa: E731
        f"{v:.4f}" if isinstance(v, float) else show(v) if isinstance(v, int) else str(v))  # fmt: skip
    columns = list(dict.fromkeys(("measure", "kind", "place", "n", "reliability", "median", "q25", "q75",
                                  *(k for r in rs for k in r))))  # fmt: skip
    table = [columns] + [[cell(k, r.get(k)) for k in columns] for r in rs]
    lines = text(rs, len(keep), state, groups)
    check([*lines, *(",".join(r) for r in table)], identifiers(cfg), "head map")
    with open(out / "head_map.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(table)
    (out / "head_map.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    try:
        draw(out / "head_map.csv", out / "head_map.png")
    except ImportError:
        print("\nNo figure: matplotlib is missing. Install it, or draw it outside with --draw head_map.csv")
    print(f"\nfor export (read it first): {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
