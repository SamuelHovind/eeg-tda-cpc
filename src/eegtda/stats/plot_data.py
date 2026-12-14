"""Stage 9 plot data: the aggregate file the outcome plots are drawn from (the contract).

Stage 9 v2 writes results/stats/{discovery|confirmation}/plot_data.json; `python -m eegtda.plots
stats <file>` draws the core outcome plots from it (eegtda/plots/stats.py). Everything in it is an
aggregate: quantiles, means, curves, CIs, counts per group. It is masked like the pilot export (a
part resting on fewer than 5 patients keeps "n": "<5" and loses its numbers), so the same file can
leave the secure side and the plots can be drawn outside. Plots of individual patients are not
made from it.

Every top-level part except "analysis" and "groups" is optional; a plot whose part is missing is
skipped. Shapes (G = grid points, F = FPR grid points):

  analysis        "discovery" | "confirmation"
  groups          ["CPC 1-2", "CPC 3", "CPC 4-5"]  (ordered, best outcome first)
  readout         {"key": "cand_...", "label": "Bars above null"}
  readout_by_group
                  {group: {"n", "q05", "q25", "q50", "q75", "q95", "mean", "se"}}
  primary         {"label": "Trend per group step (SD units)", "estimate", "ci": [lo, hi], "p",
                   "n"}
  excess_curve_by_group
                  {"grid": [G], "groups": {group: {"n", "mean": [G], "lo": [G], "hi": [G]}},
                   "trend": {"label", "estimate": [G], "lo": [G], "hi": [G],
                             "significant": [G bool]}}    (lo/hi of the trend: simultaneous band)
  roc             {"positive": "CPC 3-5", "n", "fpr": [F],
                   "models": {"M0": {"label", "tpr": [F], "auc", "auc_ci": [lo, hi]},
                              "M1": {...}},
                   "delta_auc": {"estimate", "ci": [lo, hi]}}     (out-of-fold, pooled over folds)
  calibration     {"models": {"M0": {"bins": [{"n", "predicted", "observed"}], "slope",
                                     "intercept"}, "M1": {...}}}
  signal_quality  {column: {"label", "spearman_with_readout",
                           "bins": [{"n", "lower", "upper", "mean", "se", "groups": {group: n}}]}}
                  (quintiles of nu_edge_reliability and bm_amplitude; readout mean and group mix)
  forest          [{"analysis", "n", "available": bool, "note",
                    "effect": {"estimate", "ci": [lo, hi]},
                    "delta_auc": {"estimate", "ci": [lo, hi]}}]   (first row: the primary analysis)

M0 = nuisance covariates + classical measures + clique counts; M1 = M0 + the topology readout.
"""

from __future__ import annotations

import math
from typing import Any

GROUPS = ("CPC 1-2", "CPC 3", "CPC 4-5")
PARTS = (
    "readout",
    "readout_by_group",
    "primary",
    "excess_curve_by_group",
    "roc",
    "calibration",
    "forest",
    "signal_quality",
)
QUANTILES = ("q05", "q25", "q50", "q75", "q95")


def num(x: Any) -> float:
    """A float, or NaN for a missing or masked value (None, "<5")."""
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return math.nan
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def _len(x: Any) -> int | None:
    return len(x) if isinstance(x, list) else None


def problems(d: dict) -> list[str]:
    """Structural problems of a plot-data dict (empty = valid). Masked values are allowed anywhere
    a number is expected; wrong shapes and unknown groups are not."""
    out: list[str] = []
    if d.get("analysis") not in ("discovery", "confirmation"):
        out.append("analysis must be 'discovery' or 'confirmation'")
    groups = d.get("groups")
    if not isinstance(groups, list) or not groups:
        out.append("groups must be a non-empty list")
        groups = list(GROUPS)
    unknown = set(d) - {"analysis", "groups", "subset", *PARTS}
    if unknown:
        out.append(f"unknown parts: {sorted(unknown)}")
    rbg = d.get("readout_by_group")
    if rbg is not None:
        for g in rbg:
            if g not in groups:
                out.append(f"readout_by_group: unknown group {g!r}")
    ec = d.get("excess_curve_by_group")
    if ec is not None:
        g_len = _len(ec.get("grid"))
        if not g_len:
            out.append("excess_curve_by_group.grid must be a non-empty list")
        for g, c in (ec.get("groups") or {}).items():
            if g not in groups:
                out.append(f"excess_curve_by_group: unknown group {g!r}")
            for k in ("mean", "lo", "hi"):
                if c.get(k) is not None and _len(c.get(k)) != g_len:
                    out.append(f"excess_curve_by_group.groups[{g!r}].{k}: length != grid")
        tr = ec.get("trend")
        if tr is not None:
            for k in ("estimate", "lo", "hi", "significant"):
                if tr.get(k) is not None and _len(tr.get(k)) != g_len:
                    out.append(f"excess_curve_by_group.trend.{k}: length != grid")
    roc = d.get("roc")
    if roc is not None:
        f_len = _len(roc.get("fpr"))
        if not f_len:
            out.append("roc.fpr must be a non-empty list")
        for m, v in (roc.get("models") or {}).items():
            if v.get("tpr") is not None and _len(v.get("tpr")) != f_len:
                out.append(f"roc.models[{m!r}].tpr: length != fpr")
    cal = d.get("calibration")
    if cal is not None:
        for m, v in (cal.get("models") or {}).items():
            if not isinstance(v.get("bins"), list):
                out.append(f"calibration.models[{m!r}].bins must be a list")
    forest = d.get("forest")
    if forest is not None:
        if not isinstance(forest, list):
            out.append("forest must be a list of rows")
        else:
            for i, row in enumerate(forest):
                if "analysis" not in row:
                    out.append(f"forest[{i}]: no 'analysis' name")
    sq = d.get("signal_quality")
    if sq is not None:
        for col, v in sq.items():
            if not isinstance(v.get("bins"), list):
                out.append(f"signal_quality[{col!r}].bins must be a list")
                continue
            for b in v["bins"]:
                for g in b.get("groups") or {}:
                    if g not in groups:
                        out.append(f"signal_quality[{col!r}]: unknown group {g!r}")
    return out


def validate(d: dict) -> dict:
    p = problems(d)
    if p:
        raise ValueError("plot data: " + "; ".join(p))
    return d
