"""Quantitative description of what drives a group difference (replaces expert EEG review).

Three questions, all answered from stored numbers:

* WHERE on the filtration scale do the groups differ (`describe_scale_regions`);
* WHICH patients move the primary statistic (`patient_influence`);
* WHAT do the driving windows look like compared with matched windows (`describe_windows`):
  standardized differences in the window benchmarks and the background-class mix, plus whichever
  annotations exist in the window table.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

_READING = {
    "h0": (
        "H0: bars die at minimum-spanning-tree edge lengths. Small scales reflect the spacing "
        "between neighbouring windows (local density); large scales reflect the longest jumps "
        "(isolated or abruptly different states)."
    ),
    "h1": (
        "H1: loops close at about the scale where a ring of states is a connected chain and are "
        "filled at about the scale where its diameter is spanned; under noise most H1 bars cluster "
        "just below the median pairwise distance."
    ),
}


def describe_scale_regions(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten the significant filtration-scale intervals found by the simultaneous curve test
    (`stats.analysis.group_curve_analysis` summary) into a table-ready list, with a plain reading of
    what that scale range means for H0 or H1. Intervals are in units of the cloud's median pairwise
    distance."""
    rows = []
    for key, tests in summary.items():
        kind, hdim = key.split("_")[0], key.split("_")[1]
        for test_name, res in tests.items():
            for iv in res["intervals"]:
                rows.append(
                    {
                        "curve": key, "kind": kind, "homology": hdim, "test": test_name,
                        "level": iv["level"], "scale_start": iv["start"], "scale_stop": iv["stop"],
                        "p_global": res["p_global"], "reading": _READING[hdim],
                    }
                )  # fmt: skip
    return rows


def patient_influence(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Leave-one-out change in the primary trend statistic T = ||Xc' yc||^2 / (yc' yc).

    Returns, for each patient, T_full - T_without_patient: positive values mean the patient
    strengthens the group difference, large magnitudes flag patients that drive it.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    def stat(xs: np.ndarray, ys: np.ndarray) -> float:
        xc, yc = xs - xs.mean(axis=0), ys - ys.mean()
        return float(np.sum((yc @ xc) ** 2) / (yc @ yc))

    full = stat(x, y)
    keep = np.ones(len(y), dtype=bool)
    out = np.empty(len(y))
    for i in range(len(y)):
        keep[i] = False
        out[i] = full - stat(x[keep], y[keep])
        keep[i] = True
    return out


def describe_windows(
    selected: pd.DataFrame, reference: pd.DataFrame, columns: list[str], class_column: str = "background_class"
) -> dict[str, Any]:
    """Standardized mean differences (selected minus reference, in reference SDs) of numeric window
    columns, and the background-class composition of both sets."""
    out: dict[str, Any] = {"n_selected": int(len(selected)), "n_reference": int(len(reference)), "smd": {}}
    for col in columns:
        sd = reference[col].std(ddof=1)
        out["smd"][col] = float((selected[col].mean() - reference[col].mean()) / sd) if sd > 0 else float("nan")
    if class_column in selected and class_column in reference:
        out["class_mix"] = {
            "selected": selected[class_column].value_counts(normalize=True).round(4).to_dict(),
            "reference": reference[class_column].value_counts(normalize=True).round(4).to_dict(),
        }
    return out
