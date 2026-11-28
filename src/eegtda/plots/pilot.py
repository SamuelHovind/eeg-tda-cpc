"""Core pilot plots (Stage 7), drawn from the masked export, outside the secure side.

    python -m eegtda.plots pilot results/export/pilot [--rules configs/pilot_rules.yaml] [--out DIR]

Reads pilot_report.json and decide_trace.json (the export, or results/pilot/ itself: same format)
and writes PNG and PDF:

  candidate_map     noise-adjusted reliability against unique reliable variance per candidate, one
                    panel per readout, with the gate region; the chosen candidate (or, without one,
                    the candidate that got furthest through the gates) is ringed
  null_calibration  own-null false-positive rate on surrogates-as-data, with Bradley's band
  planted_rings     detection of a planted 4-electrode ring against its strength
  loop_presence     share with a bar above the null against the calibrated false rate (the loop gate)
  excess_curves     mean excess Betti-1 curve over edge density, data and surrogates-as-data

Thresholds come from the pre-registered rules file (configs/pilot_rules.yaml), with the same
defaults if it is not given. Masked values ("<5", null) are left out of a panel and counted in its
subtitle, never drawn as zero.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from eegtda.plots.style import (
    AGG_LABEL,
    AGG_MARKER,
    AXIS,
    BAND,
    FAMILY_COLOR,
    INK,
    INK_2,
    NEUTRAL,
    NULL_LABEL,
    RANKING_LABEL,
    RANKINGS,
    READOUT_LABEL,
    SURFACE,
    family,
    headline,
    hgrid,
    is_distance,
    num,
    save,
    style,
    vgrid,
)

DEFAULT_RULES: dict = {
    "calibration": {"false_positive_band": [0.025, 0.075], "surrogate_lower_tail_max": 0.075},
    "reliability": {"floor": 0.5, "floor_noise_adjusted": 0.4},
    "redundancy": {"min_unique_vs_all": 0.10},
    "loops": {"min_ratio_to_false_rate": 2.0, "alpha": 0.05},
    "sensitivity": {"min_detection": 0.8, "at_strength_sd": 4},
}
GATE_ORDER = ("ranking", "calibration", "own null preferred", "reliability", "uniqueness",
              "no loops", "sensitivity", None)  # fmt: skip
PLOTS = ("candidate_map", "null_calibration", "planted_rings", "loop_presence", "excess_curves")


class MissingData(ValueError):
    """The report lacks what a plot needs (e.g. an export from before the plot existed)."""


# ---- inputs ------------------------------------------------------------------------------------
def load_rules(path: Path | None) -> dict:
    rules = {k: dict(v) for k, v in DEFAULT_RULES.items()}
    if path is not None and Path(path).exists():
        import yaml

        loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        for k, v in loaded.items():
            if isinstance(v, dict) and k in rules:
                rules[k].update(v)
            else:
                rules[k] = v
    return rules


def load_pilot(directory: Path) -> tuple[dict, dict | None]:
    d = Path(directory)
    rep_f = d / "pilot_report.json"
    if not rep_f.exists():
        raise FileNotFoundError(f"{rep_f} not found (run Stage 7 and the export first)")
    rep = json.loads(rep_f.read_text(encoding="utf-8"))
    tr_f = d / "decide_trace.json"
    trace = json.loads(tr_f.read_text(encoding="utf-8")) if tr_f.exists() else None
    return rep, trace


def residual_terms(trace: dict | None) -> str:
    p = ((trace or {}).get("proposals") or {}).get("residual_terms") or {}
    return str(p.get("value") or "node")


def shown_rankings(trace: dict | None) -> tuple[str, ...]:
    """Raw plus the decided variant of the two residual families (residual_terms is decided
    before the candidates are compared, so the other variant is not a contender)."""
    dist = residual_terms(trace) == "node_distance"
    return ("raw", "noderes_dist" if dist else "noderes", "residperm_dist" if dist else "residperm")


def highlight(trace: dict | None) -> tuple[str | None, str]:
    """(key, label): the chosen candidate, or the one that failed at the latest gate."""
    if not trace:
        return None, ""
    entries = trace.get("trace") or []
    chosen = trace.get("chosen")
    if chosen is None and trace.get("verdict") == "GREEN":
        reason = str(trace.get("reason", ""))
        chosen = reason.split("chosen ", 1)[1].split()[0] if "chosen " in reason else None
    if chosen:
        return chosen, "chosen"
    rank = {g: i for i, g in enumerate(GATE_ORDER)}
    ok = [t for t in entries if t.get("failed") in rank]
    if not ok:
        return None, ""
    best = max(ok, key=lambda t: (rank[t.get("failed")], num(t.get("unique_vs_all"))))
    return best["key"], f"furthest: stopped at {best.get('failed')}"


def _key_parts(key: str) -> tuple[str, str, str, str]:
    body = key[len("cand_") :]
    for tag in sorted(RANKINGS, key=len, reverse=True):
        if body.startswith(tag + "_"):
            null, agg, readout = body[len(tag) + 1 :].split("_")
            return tag, null, agg, readout
    raise ValueError(f"not a candidate key: {key!r}")


def candidate_label(key: str) -> str:
    tag, null, agg, readout = _key_parts(key)
    return f"{RANKING_LABEL[tag]}, {NULL_LABEL[null]}, {AGG_LABEL[agg]}"


# ---- plots -------------------------------------------------------------------------------------
def candidate_map(rep: dict, trace: dict | None, rules: dict, out: Path) -> list[Path]:
    if not trace or not trace.get("trace"):
        raise MissingData("decide_trace.json is needed for the candidate map")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    entries = trace["trace"]
    tags = shown_rankings(trace)
    hl_key, hl_label = highlight(trace)
    x_gate = rules["reliability"]["floor_noise_adjusted"]
    y_gate = rules["redundancy"]["min_unique_vs_all"]
    pts = [t for t in entries if t["tag"] in tags]
    xs = [num(t.get("reliability_noise_adjusted")) for t in pts]
    ys = [num(t.get("unique_vs_all")) for t in pts]
    fin = [v for v in ys if math.isfinite(v)] + [y_gate, 0.0]
    y_lo, y_hi = min(fin) - 0.08, max(max(fin) + 0.08, y_gate + 0.15)
    excluded = {f for f in ("raw", "noderes", "residperm")
                if all(t.get("failed") == "ranking" for t in pts if family(t["tag"]) == f)}  # fmt: skip
    with style() as plt:
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.4), sharey=True)
        fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.30, wspace=0.08)
        missing = 0
        for ax, readout in zip(axes, ("bars", "auc", "maxpers")):
            ax.add_patch(Rectangle((x_gate, y_gate), 1.05 - x_gate, y_hi - y_gate, color=BAND,
                                   lw=0, zorder=0))  # fmt: skip
            ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
            for t, x, y in zip(pts, xs, ys):
                if t["readout"] != readout:
                    continue
                if not (math.isfinite(x) and math.isfinite(y)):
                    missing += 1
                    continue
                c = FAMILY_COLOR[family(t["tag"])]
                ax.scatter([x], [y], s=42, marker=AGG_MARKER[t["agg"]], linewidths=1.4,
                           facecolors=c if t["null"] == "own" else SURFACE, edgecolors=c,
                           zorder=3)  # fmt: skip
                if t["key"] == hl_key:
                    ax.scatter([x], [y], s=190, marker="o", facecolors="none", edgecolors=INK,
                               linewidths=0.9, zorder=4)  # fmt: skip
                    ax.annotate(hl_label, (x, y), xytext=(12, 0), textcoords="offset points",
                                ha="left", va="center", fontsize=8, color=INK)  # fmt: skip
            ax.set_title(READOUT_LABEL[readout])
            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(y_lo, y_hi)
            ax.set_xlabel("Reliability, noise-adjusted")
            hgrid(ax)
        axes[0].set_ylabel("Unique reliable variance")
        blank = Line2D([], [], ls="", label=" ")
        handles = [  # three columns: ranking, aggregation (shape), null (fill)
            *(Line2D([], [], ls="", marker="o", ms=7, color=FAMILY_COLOR[family(t)],
                     label=RANKING_LABEL[t] + (" (excluded at the ranking gate)"
                                               if family(t) in excluded else ""))
              for t in tags),
            Line2D([], [], ls="", marker="o", ms=7, mfc=INK_2, mec=INK_2,
                   label="circle: per window"),
            Line2D([], [], ls="", marker="s", ms=7, mfc=INK_2, mec=INK_2,
                   label="square: patient mean"),
            blank,
            Line2D([], [], ls="", marker="D", ms=6, mfc=INK_2, mec=INK_2,
                   label="filled: own null"),
            Line2D([], [], ls="", marker="D", ms=6, mfc=SURFACE, mec=INK_2, mew=1.4,
                   label="hollow: surrogate null"),
            Patch(color=BAND, label="passes both gates"),
        ]  # fmt: skip
        fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0),
                   columnspacing=3.0)  # fmt: skip
        n = rep.get("n_with_topology")
        sub = (f"{n} pilot patients. Shaded: noise-adjusted reliability >= {x_gate:g} and unique "
               f">= {y_gate:g}; raw reliability must also be >= {rules['reliability']['floor']:g}. "
               f"Residual terms: {residual_terms(trace)}. Verdict: {trace.get('verdict')}.")  # fmt: skip
        if missing:
            sub += f" {missing} candidates without both values are not shown."
        headline(fig, "Which candidates are reliable and not redundant?", sub)
        return save(fig, out, "candidate_map")


def null_calibration(rep: dict, trace: dict | None, rules: dict, out: Path) -> list[Path]:
    cal = rep.get("null_calibration") or {}
    own = cal.get("own_null_with_surrogates_as_data") or {}
    if not own:
        raise MissingData("null_calibration.own_null_with_surrogates_as_data is empty")
    lo_b, hi_b = rules["calibration"]["false_positive_band"]
    rows = [(t, a) for t in RANKINGS for a in ("win", "static")]
    with style() as plt:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        fig.subplots_adjust(left=0.34, right=0.97, top=0.82, bottom=0.12)
        ax.axvspan(lo_b, hi_b, color=BAND, lw=0, zorder=0)
        ax.axvline(cal.get("nominal", 0.05), color=AXIS, lw=0.8, zorder=1)
        labels, x_max = [], hi_b
        for i, (tag, agg) in enumerate(rows):
            y = len(rows) - 1 - i
            fpr = (own.get(f"{tag}_{agg}") or {}).get("false_positive_rate") or {}
            r, lo, hi = num(fpr.get("rate")), num(fpr.get("ci_low")), num(fpr.get("ci_high"))
            labels.append(f"{RANKING_LABEL[tag]} · {AGG_LABEL[agg]}")
            if not math.isfinite(r):
                ax.text(0.001, y, "masked or missing", va="center", fontsize=8, color=INK_2)
                continue
            c = FAMILY_COLOR[family(tag)]
            ax.plot([lo, hi], [y, y], color=c, lw=1.4, zorder=2)
            ax.scatter([r], [y], s=40, marker=AGG_MARKER[agg], linewidths=1.4, edgecolors=c,
                       facecolors=SURFACE if is_distance(tag) else c, zorder=3)  # fmt: skip
            x_max = max(x_max, hi if math.isfinite(hi) else r)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(labels[::-1])
        ax.set_xlim(0, x_max * 1.12)
        ax.xaxis.set_major_formatter(_pct())
        ax.set_xlabel("False-positive rate (surrogates fed in as data), 95 % CI")
        vgrid(ax)
        lt = cal.get("surrogate_lower_tail") or {}
        sub = (f"Share of coupling-free windows with a bar above the own null. Shaded: "
               f"{lo_b:.1%} to {hi_b:.1%} (Bradley's liberal band at 5 %). "
               f"Hollow: + distance term.")  # fmt: skip
        pooled = num(lt.get("pooled"))
        if math.isfinite(pooled):
            sub += (
                f" Surrogate null check: {pooled:.1%} of data edges below the surrogates' "
                f"5th percentile (at most {rules['calibration']['surrogate_lower_tail_max']:.1%})."
            )
        headline(fig, "Are the own nulls calibrated?", sub)
        return save(fig, out, "null_calibration")


def planted_rings(rep: dict, trace: dict | None, rules: dict, out: Path) -> list[Path]:
    pl = rep.get("planted_loops") or {}
    cands = pl.get("candidates") or {}
    if not cands:
        raise MissingData("planted_loops.candidates is empty")
    from matplotlib.lines import Line2D

    strengths = [float(s) for s in pl.get("strengths_sd") or []]
    det_min = rules["sensitivity"]["min_detection"]
    at = float(rules["sensitivity"]["at_strength_sd"])
    with style() as plt:
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
        fig.subplots_adjust(left=0.08, right=0.99, top=0.80, bottom=0.24, wspace=0.08)
        for ax, agg in zip(axes, ("win", "static")):
            ax.axhline(det_min, color=AXIS, lw=0.8, zorder=1)
            ax.axvline(at, color=AXIS, lw=0.8, zorder=1)
            for tag in RANKINGS:
                s = ((cands.get(f"{tag}_own_{agg}") or {}).get("strengths_sd")) or {}
                if not s:
                    continue
                un = [num((v.get("unplanted") or {}).get("rate")) for v in s.values()]
                un_f = [u for u in un if math.isfinite(u)]
                xs = [0.0] + strengths
                ys = [float(np.mean(un_f)) if un_f else math.nan] + [
                    num(
                        ((s.get(f"{k:g}") or s.get(str(k)) or {}).get("detection") or {}).get(
                            "rate"
                        )
                    )
                    for k in strengths
                ]
                ax.plot(xs, ys, color=FAMILY_COLOR[family(tag)],
                        ls="--" if is_distance(tag) else "-", marker=AGG_MARKER[agg], ms=5,
                        mfc=SURFACE if is_distance(tag) else FAMILY_COLOR[family(tag)],
                        zorder=3)  # fmt: skip
            ax.set_title("Readout per window" if agg == "win" else "Readout of the patient mean")
            ax.set_xticks([0.0] + strengths)
            ax.set_xticklabels(["none"] + [f"{k:g}" for k in strengths])
            ax.set_ylim(-0.02, 1.02)
            ax.yaxis.set_major_formatter(_pct())
            ax.set_xlabel("Ring strength (x edge-noise SD)")
            hgrid(ax)
        axes[0].set_ylabel("Ring detected")
        handles = [Line2D([], [], color=FAMILY_COLOR[family(t)], ls="--" if is_distance(t) else "-",
                          label=RANKING_LABEL[t]) for t in RANKINGS]  # fmt: skip
        fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0))
        sub = (f"A chordless 4-electrode ring planted in real pilot windows; detected = at least one "
               f"bar above the own null ('none' = the same windows unplanted: the false rate). "
               f"Gate: at least {det_min:.0%} at {at:g} SD. {rep.get('n_with_topology')} patients.")  # fmt: skip
        headline(fig, "Can each candidate see a loop?", sub)
        return save(fig, out, "planted_rings")


def loop_presence(rep: dict, trace: dict | None, rules: dict, out: Path) -> list[Path]:
    if not trace or not trace.get("trace"):
        raise MissingData("decide_trace.json is needed for the loop gate")
    lp = (rep.get("loop_presence") or {}).get("candidates") or {}
    by_key = {t["key"]: t for t in trace["trace"]}
    ratio = rules["loops"]["min_ratio_to_false_rate"]
    rows = [(t, n) for t in RANKINGS for n in ("own", "surr")]
    reached = {"no loops", "sensitivity", None}  # candidates the loop gate was applied to
    from matplotlib.lines import Line2D

    with style() as plt:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5.0), sharey=True)
        fig.subplots_adjust(left=0.25, right=0.98, top=0.82, bottom=0.17, wspace=0.08)
        labels = [f"{RANKING_LABEL[t]} · {NULL_LABEL[n]}" for t, n in rows]
        for ax, agg in zip(axes, ("win", "static")):
            x_max = 0.05
            for i, (tag, null) in enumerate(rows):
                y = len(rows) - 1 - i
                t = by_key.get(f"cand_{tag}_{null}_{agg}_bars") or {}
                sw = ((lp.get(f"{tag}_{null}") or {}).get(agg) or {}).get("share_with_bar") or {}
                share, lo, hi = num(sw.get("rate")), num(sw.get("ci_low")), num(sw.get("ci_high"))
                fpr = num(t.get("false_positive_rate"))
                c = FAMILY_COLOR[family(tag)]
                alpha = 1.0 if t.get("failed", "x") in reached else 0.35
                if math.isfinite(share):
                    ax.plot([lo, hi], [y, y], color=c, lw=1.4, alpha=alpha, zorder=2)
                    ax.scatter([share], [y], s=38, color=c, alpha=alpha, zorder=3)
                    x_max = max(x_max, hi if math.isfinite(hi) else share)
                if math.isfinite(fpr):
                    ax.scatter([fpr], [y], s=38, facecolors=SURFACE, edgecolors=INK_2,
                               linewidths=1.2, alpha=alpha, zorder=4)  # fmt: skip
                    if alpha == 1.0:
                        ax.scatter([ratio * fpr], [y], s=70, marker="|", color=INK,
                                   linewidths=1.2, zorder=4)  # fmt: skip
                    x_max = max(x_max, ratio * fpr)
            ax.set_xlim(0, x_max * 1.1)
            ax.xaxis.set_major_formatter(_pct())
            ax.set_title("Windows with a bar (readout per window)" if agg == "win"
                         else "Patients with a bar (patient mean)")  # fmt: skip
            ax.set_xlabel("Share with a bar above the null")
            vgrid(ax)
        axes[0].set_yticks(range(len(rows)))
        axes[0].set_yticklabels(labels[::-1])
        handles = [
            Line2D([], [], ls="-", marker="o", color=INK_2, label="observed share, 95 % CI"),
            Line2D([], [], ls="", marker="o", mfc=SURFACE, mec=INK_2,
                   label="calibrated false rate (own null)"),
            Line2D([], [], ls="", marker="|", ms=10, mew=1.2, color=INK,
                   label=f"{ratio:g} x false rate (gate)"),
        ]  # fmt: skip
        fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
        sub = (f"Gate for the bars readout: observed share at least {ratio:g} x the false rate on "
               f"surrogates-as-data, and one-sided binomial p < {rules['loops']['alpha']:g}. "
               f"Faded: stopped at an earlier gate, so the loop gate was not applied. "
               f"Colour: ranking family.")  # fmt: skip
        headline(fig, "Are there loops in the data?", sub)
        return save(fig, out, "loop_presence")


def excess_curves(rep: dict, trace: dict | None, rules: dict, out: Path) -> list[Path]:
    ec = rep.get("excess_curves")
    if not ec or not ec.get("candidates"):
        raise MissingData("excess_curves missing: rerun Stage 7 and the export with this version")
    grid = np.asarray(ec["grid"], dtype=float)
    hl_key, _ = highlight(trace)
    null, agg = ("own", "static")
    if hl_key:
        _, null, agg, _ = _key_parts(hl_key)
    own_cal = (rep.get("null_calibration") or {}).get("own_null_with_surrogates_as_data") or {}
    tags = shown_rankings(trace)

    def arr(v: Any) -> np.ndarray:
        return (
            np.array([num(u) for u in v], dtype=float)
            if isinstance(v, list)
            else np.full(grid.size, np.nan)
        )

    series = []
    for tag in tags:
        d = ec["candidates"].get(f"{tag}_{null}_{agg}") or {}
        ref = (own_cal.get(f"{tag}_{agg}") or {}).get("excess_curve") or {} if null == "own" else {}
        series.append((tag, d, ref))
    active = np.zeros(grid.size, dtype=bool)
    for _, d, ref in series:
        for c in (d, ref):
            m = arr(c.get("mean"))
            active |= np.isfinite(m) & (np.abs(m) > 1e-3)
    x_hi = float(grid[np.nonzero(active)[0].max()]) + 0.05 if active.any() else 1.0
    x_hi = min(1.0, max(x_hi, 0.5))
    with style() as plt:
        from matplotlib.lines import Line2D

        fig, axes = plt.subplots(1, len(tags), figsize=(10.5, 3.9), sharey=True)
        fig.subplots_adjust(left=0.07, right=0.99, top=0.78, bottom=0.25, wspace=0.08)
        for ax, (tag, d, ref) in zip(axes, series):
            ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
            c = FAMILY_COLOR[family(tag)]
            for curve, colour, z, ls in ((ref, NEUTRAL, 2, "--"), (d, c, 3, "-")):
                m, se = arr(curve.get("mean")), arr(curve.get("se"))
                if not np.isfinite(m).any():
                    continue
                ok = np.isfinite(se)
                ax.fill_between(grid[ok], (m - 1.96 * se)[ok], (m + 1.96 * se)[ok], color=colour,
                                alpha=0.14, lw=0, zorder=z)  # fmt: skip
                ax.plot(grid, m, color=colour, ls=ls, zorder=z + 0.5)
            if not np.isfinite(arr(d.get("mean"))).any():
                ax.text(0.5, 0.5, "masked or missing", transform=ax.transAxes, ha="center",
                        color=INK_2)  # fmt: skip
            ax.set_title(f"{RANKING_LABEL[tag]} (n = {d.get('n')})")
            ax.set_xlim(0, x_hi)
            ax.set_xlabel("Edge density")
            hgrid(ax)
        axes[0].set_ylabel("Excess Betti-1 (data - null)")
        handles = [
            Line2D([], [], color=INK, lw=1.6, label="pilot data (colour: ranking), 95 % band")
        ]
        if null == "own":
            handles.append(
                Line2D(
                    [],
                    [],
                    color=NEUTRAL,
                    lw=1.6,
                    ls="--",
                    label="surrogates fed in as data (coupling-free reference)",
                )
            )
        fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
        sub = (f"Mean over pilot patients of the Betti-1 curve minus the null's mean curve "
               f"({NULL_LABEL[null]}, {AGG_LABEL[agg]}); above 0: more loops than chance at that "
               f"density. The area under the curve is the 'excess area' readout.")  # fmt: skip
        headline(fig, "Where in the filtration do loops beat chance?", sub)
        return save(fig, out, "excess_curves")


def _pct() -> Any:
    from matplotlib.ticker import FuncFormatter

    return FuncFormatter(lambda v, _: f"{v:.0%}" if v >= 0.1 or v == 0 else f"{v:.1%}")


DRAW = {
    "candidate_map": candidate_map,
    "null_calibration": null_calibration,
    "planted_rings": planted_rings,
    "loop_presence": loop_presence,
    "excess_curves": excess_curves,
}


def draw_all(directory: Path, out: Path, rules_path: Path | None = None) -> dict:
    """Every core pilot plot; {'written': [paths], 'skipped': {plot: reason}}."""
    rep, trace = load_pilot(directory)
    rules = load_rules(rules_path)
    written: list[Path] = []
    skipped: dict[str, str] = {}
    for name in PLOTS:
        try:
            written += DRAW[name](rep, trace, rules, Path(out))
        except MissingData as e:
            skipped[name] = str(e)
    return {"written": written, "skipped": skipped}
