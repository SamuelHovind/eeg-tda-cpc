"""Core outcome plots (Stage 9), drawn from the aggregate plot-data file (stats/plot_data.py).

    python -m eegtda.plots stats results/stats/confirmation/plot_data.json [--out DIR]

  readout_by_group       the chosen readout per outcome group (box from the 5th/25th/50th/75th/95th
                         percentiles), with n and the primary test in the subtitle
  excess_curve_by_group  mean excess Betti-1 curve per group with bands, and the trend across groups
                         per edge density with its simultaneous band (significant densities shaded)
  roc_calibration        out-of-fold ROC and calibration of M0 (nuisance + classical + clique counts)
                         and M1 (M0 + topology) for CPC 1-2 vs 3-5
  forest                 primary effect and AUROC gain with CIs, for the main analysis and every
                         sensitivity analysis

Only aggregates go in, so the plots can be drawn outside from the masked export. A group or row that
is masked (fewer than 5 patients) or missing is left out and named in the subtitle.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from eegtda.plots.style import (
    AXIS,
    BAND,
    BLUE,
    GROUP_COLORS,
    INK,
    INK_2,
    NEUTRAL,
    SURFACE,
    headline,
    hgrid,
    note,
    num,
    save,
    style,
    vgrid,
)
from eegtda.stats.plot_data import QUANTILES, validate

PLOTS = ("readout_by_group", "excess_curve_by_group", "roc_calibration", "forest")


class MissingPart(ValueError):
    pass


def load(path: Path) -> dict:
    return validate(json.loads(Path(path).read_text(encoding="utf-8")))


def _arr(v: Any, size: int) -> np.ndarray:
    return (
        np.array([num(u) for u in v], dtype=float) if isinstance(v, list) else np.full(size, np.nan)
    )


def _fmt_ci(e: Any) -> str:
    est, ci = num((e or {}).get("estimate")), (e or {}).get("ci") or [None, None]
    if not math.isfinite(est):
        return "not available"
    return f"{est:.2f} (95 % CI {num(ci[0]):.2f} to {num(ci[1]):.2f})"


def _p(p: Any) -> str:
    v = num(p)
    if not math.isfinite(v):
        return "p not available"
    return "p < 0.001" if v < 0.001 else f"p = {v:.3f}"


def _readout_label(d: dict) -> str:
    return str((d.get("readout") or {}).get("label") or "Topology readout")


def _analysis(d: dict) -> str:
    return "Confirmation" if d.get("analysis") == "confirmation" else "Discovery"


# ---- plots -------------------------------------------------------------------------------------
def readout_by_group(d: dict, out: Path) -> list[Path]:
    rbg = d.get("readout_by_group")
    if not rbg:
        raise MissingPart("readout_by_group")
    groups = list(d["groups"])
    stats, labels, masked = [], [], []
    for i, g in enumerate(groups):
        q = rbg.get(g) or {}
        vals = [num(q.get(k)) for k in QUANTILES]
        n = q.get("n")
        labels.append(f"{g}\nn = {n}")
        if not all(math.isfinite(v) for v in vals):
            masked.append(g)
            continue
        stats.append({"whislo": vals[0], "q1": vals[1], "med": vals[2], "q3": vals[3],
                      "whishi": vals[4], "label": "", "pos": i})  # fmt: skip
    with style() as plt:
        fig, ax = plt.subplots(figsize=(6.2, 4.6))
        fig.subplots_adjust(left=0.14, right=0.97, top=0.80, bottom=0.14)
        for s in stats:
            pos = s.pop("pos")
            ax.bxp([s], positions=[pos], widths=0.36, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": BLUE, "edgecolor": BLUE, "alpha": 0.18},
                   medianprops={"color": BLUE, "linewidth": 2.0},
                   whiskerprops={"color": BLUE, "linewidth": 1.2},
                   capprops={"color": BLUE, "linewidth": 1.2})  # fmt: skip
        for i, g in enumerate(groups):
            m = num((rbg.get(g) or {}).get("mean"))
            if math.isfinite(m):
                ax.scatter([i], [m], s=36, marker="D", color=SURFACE, edgecolors=INK, zorder=4)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_ylabel(_readout_label(d))
        hgrid(ax)
        pr = d.get("primary") or {}
        sub = (f"{_analysis(d)} set. Box: 25th-75th percentile, line: median, whiskers: 5th-95th "
               f"percentile, diamond: mean. Primary test ({pr.get('label', 'trend')}): "
               f"{_fmt_ci(pr)}, {_p(pr.get('p'))}.")  # fmt: skip
        if masked:
            sub += f" Masked (< 5 patients): {', '.join(masked)}."
        headline(fig, f"{_readout_label(d)} by outcome group", sub)
        return save(fig, out, "readout_by_group")


def excess_curve_by_group(d: dict, out: Path) -> list[Path]:
    ec = d.get("excess_curve_by_group")
    if not ec:
        raise MissingPart("excess_curve_by_group")
    grid = np.asarray(ec["grid"], dtype=float)
    groups = list(d["groups"])
    with style() as plt:
        from matplotlib.lines import Line2D

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 6.4), sharex=True,
                                       gridspec_kw={"height_ratios": [3, 2]})  # fmt: skip
        fig.subplots_adjust(left=0.12, right=0.97, top=0.85, bottom=0.15, hspace=0.12)
        ax1.axhline(0, color=AXIS, lw=0.8)
        handles, masked, active = [], [], np.zeros(grid.size, dtype=bool)
        for g, colour in zip(groups, GROUP_COLORS):
            c = (ec.get("groups") or {}).get(g) or {}
            m, lo, hi = (_arr(c.get(k), grid.size) for k in ("mean", "lo", "hi"))
            if not np.isfinite(m).any():
                masked.append(g)
                continue
            active |= np.isfinite(m) & (np.abs(m) > 1e-3)
            ok = np.isfinite(lo) & np.isfinite(hi)
            ax1.fill_between(grid[ok], lo[ok], hi[ok], color=colour, alpha=0.14, lw=0)
            ax1.plot(grid, m, color=colour, lw=1.8)
            handles.append(Line2D([], [], color=colour, lw=1.8, label=f"{g} (n = {c.get('n')})"))
        ax1.set_ylabel("Excess Betti-1 (data - null)")
        hgrid(ax1)
        tr = ec.get("trend") or {}
        est, lo, hi = (_arr(tr.get(k), grid.size) for k in ("estimate", "lo", "hi"))
        sig = np.array([bool(v) for v in tr.get("significant") or []], dtype=bool)
        if np.isfinite(est).any():
            ax2.axhline(0, color=AXIS, lw=0.8)
            if sig.size == grid.size and sig.any():
                step = float(np.median(np.diff(grid))) if grid.size > 1 else 0.01
                for x in grid[sig]:
                    ax2.axvspan(x - step / 2, x + step / 2, color=BAND, lw=0, zorder=0)
            ok = np.isfinite(lo) & np.isfinite(hi)
            ax2.fill_between(grid[ok], lo[ok], hi[ok], color=INK, alpha=0.10, lw=0)
            ax2.plot(grid, est, color=INK, lw=1.6)
            active |= np.isfinite(est) & (np.abs(est) > 1e-3)
        else:
            note(ax2, "trend not available")
        ax2.set_ylabel(str(tr.get("label") or "Trend per group step"))
        ax2.set_xlabel("Edge density")
        hgrid(ax2)
        x_hi = float(grid[np.nonzero(active)[0].max()]) + 0.05 if active.any() else 1.0
        ax2.set_xlim(float(grid.min()), min(float(grid.max()), max(x_hi, 0.5)))
        fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
        sub = (f"{_analysis(d)} set. Top: mean curve per group with 95 % bootstrap band. Bottom: "
               f"trend across the ordered groups at each density with its simultaneous 95 % band; "
               f"shaded where the simultaneous test is significant.")  # fmt: skip
        if masked:
            sub += f" Masked (< 5 patients): {', '.join(masked)}."
        headline(fig, "Where in the filtration do the outcome groups differ?", sub)
        return save(fig, out, "excess_curve_by_group")


def roc_calibration(d: dict, out: Path) -> list[Path]:
    roc, cal = d.get("roc"), d.get("calibration")
    if not roc and not cal:
        raise MissingPart("roc and calibration")
    colours = {"M0": NEUTRAL, "M1": BLUE}
    default_label = {"M0": "M0: covariates + classical + cliques", "M1": "M1: M0 + topology"}
    with style() as plt:
        from matplotlib.lines import Line2D

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.7))
        fig.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.22, wspace=0.25)
        handles = []
        if roc:
            fpr = np.asarray([num(v) for v in roc["fpr"]], dtype=float)
            ax1.plot([0, 1], [0, 1], color=AXIS, lw=0.8)
            for m in ("M0", "M1"):
                v = (roc.get("models") or {}).get(m) or {}
                tpr = _arr(v.get("tpr"), fpr.size)
                if not np.isfinite(tpr).any():
                    continue
                ax1.plot(fpr, tpr, color=colours[m], lw=1.8, drawstyle="steps-post")
                auc, ci = num(v.get("auc")), v.get("auc_ci") or [None, None]
                label = f"{v.get('label') or default_label[m]}, AUROC {auc:.2f} ({num(ci[0]):.2f}-{num(ci[1]):.2f})"
                handles.append(Line2D([], [], color=colours[m], lw=1.8, label=label))
            ax1.set_xlim(0, 1)
            ax1.set_ylim(0, 1.01)
            ax1.set_aspect("equal")
            ax1.set_xlabel("False-positive rate")
            ax1.set_ylabel("True-positive rate")
            ax1.set_title(f"ROC, out of fold ({roc.get('positive', 'CPC 3-5')} positive)")
            hgrid(ax1)
        else:
            note(ax1, "ROC not available")
        if cal:
            ax2.plot([0, 1], [0, 1], color=AXIS, lw=0.8)
            for m in ("M0", "M1"):
                v = (cal.get("models") or {}).get(m) or {}
                bins = [b for b in v.get("bins") or []
                        if math.isfinite(num(b.get("predicted"))) and math.isfinite(num(b.get("observed")))]  # fmt: skip
                if not bins:
                    continue
                ax2.plot([num(b["predicted"]) for b in bins], [num(b["observed"]) for b in bins],
                         color=colours[m], lw=1.4, marker="o", ms=5, mec=SURFACE, mew=1.0)  # fmt: skip
            ax2.set_xlim(0, 1)
            ax2.set_ylim(0, 1)
            ax2.set_aspect("equal")
            ax2.set_xlabel("Predicted risk of CPC 3-5")
            ax2.set_ylabel("Observed share")
            slopes = ", ".join(
                f"{m} slope {num(((cal.get('models') or {}).get(m) or {}).get('slope')):.2f}"
                for m in ("M0", "M1")
            )
            ax2.set_title(f"Calibration ({slopes})")
            hgrid(ax2)
        else:
            note(ax2, "calibration not available")
        if handles:
            fig.legend(handles=handles, loc="lower center", ncol=1, bbox_to_anchor=(0.5, 0.0))
        delta = (roc or {}).get("delta_auc")
        sub = (f"{_analysis(d)} set. Does adding the topology readout to the classical model help? "
               f"AUROC gain: {_fmt_ci(delta)}. Calibration points: bins of predicted risk "
               f"(at least 5 patients each); ideal on the diagonal, slope 1.")  # fmt: skip
        headline(fig, "Does topology add to the classical model?", sub)
        return save(fig, out, "roc_calibration")


def forest(d: dict, out: Path) -> list[Path]:
    rows = d.get("forest")
    if not rows:
        raise MissingPart("forest")
    with style() as plt:
        h = 1.6 + 0.38 * len(rows)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, h), sharey=True)
        fig.subplots_adjust(left=0.30, right=0.98, top=1 - 1.05 / h, bottom=0.55 / h, wspace=0.08)
        ys = np.arange(len(rows))[::-1]
        for ax, part, title in ((ax1, "effect", str((d.get("primary") or {}).get("label")
                                                    or "Primary effect")),
                                (ax2, "delta_auc", "AUROC gain, M1 - M0")):  # fmt: skip
            ax.axvline(0, color=AXIS, lw=0.8)
            for y, row in zip(ys, rows):
                e = row.get(part) or {}
                est, ci = num(e.get("estimate")), e.get("ci") or [None, None]
                lo, hi = num(ci[0]), num(ci[1])
                if not row.get("available", True) or not math.isfinite(est):
                    if ax is ax1:
                        text = str(row.get("note") or "not available").split(" (")[0]
                        ax.text(0.0, y, "  " + (text if len(text) <= 60 else text[:57] + "..."),
                                va="center", fontsize=8, color=INK_2,
                                transform=ax.get_yaxis_transform())  # fmt: skip
                    continue
                primary = y == ys[0]
                ax.plot([lo, hi], [y, y], color=BLUE, lw=1.6 if primary else 1.2)
                ax.scatter([est], [y], s=48 if primary else 34, marker="s" if primary else "o",
                           color=BLUE if primary else SURFACE, edgecolors=BLUE, linewidths=1.4,
                           zorder=3)  # fmt: skip
            ax.set_title(title)
            vgrid(ax)
        ax1.set_ylim(-0.7, len(rows) - 0.3)
        ax1.set_yticks(ys)
        ax1.set_yticklabels([f"{r.get('analysis')}" + (f" (n = {r.get('n')})" if r.get("n") is not None else "")
                             for r in rows])  # fmt: skip
        if len(rows) > 1:
            for ax in (ax1, ax2):
                ax.axhline(ys[0] - 0.5, color=AXIS, lw=0.6)
        headline(fig, "Does the result hold across the sensitivity analyses?",
                 f"{_analysis(d)} set. Estimates with 95 % CI; filled square: the primary analysis. "
                 "Sensitivity analyses are not tested for significance.")  # fmt: skip
        return save(fig, out, "forest")


DRAW = {
    "readout_by_group": readout_by_group,
    "excess_curve_by_group": excess_curve_by_group,
    "roc_calibration": roc_calibration,
    "forest": forest,
}


def draw_all(path: Path, out: Path) -> dict:
    d = load(path)
    written: list[Path] = []
    skipped: dict[str, str] = {}
    for name in PLOTS:
        try:
            written += DRAW[name](d, Path(out))
        except MissingPart as e:
            skipped[name] = f"part missing: {e}"
    return {"written": written, "skipped": skipped}
