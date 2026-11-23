"""Figures that compare CPC groups as wholes: mean landscapes / Betti curves per group with
patient-level bootstrap bands, and the group-difference curve with the scales where the
simultaneous permutation test finds a difference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

_COLORS = {"CPC 1": "#2b6cb0", "CPC 2": "#63a3d9", "CPC 3": "#9a9a9a", "CPC 4": "#e0884a", "CPC 5": "#b83232"}


def plot_group_curves(arrays: dict[str, Any], key: str, path: Path, level: int = 0) -> Path:
    """Two panels for one curve key: group means (CPC 1-5) with 95 % bands, and the difference
    CPC 3-5 minus CPC 1-2 with the significant scales marked (raw test; adjusted test below)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = arrays["grid"]
    entry = arrays[key]
    bands, tests = entry["bands"], entry["tests"]["contrast_1-2_vs_3-5"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for name in ("CPC 1", "CPC 2", "CPC 3", "CPC 4", "CPC 5"):
        b = bands[name]
        ax1.plot(grid, b["mean"][level], color=_COLORS[name], label=f"{name} (n={int(b['n'])})")
        ax1.fill_between(grid, b["lo"][level], b["hi"][level], color=_COLORS[name], alpha=0.15, lw=0)
    ax1.set_ylabel(f"{key.split('_')[0]} (level {level + 1})")
    ax1.legend(frameon=False, fontsize=8, ncol=2)
    ax1.set_title(key)
    diff = bands["CPC 3-5"]["mean"][level] - bands["CPC 1-2"]["mean"][level]
    ax2.axhline(0, color="k", lw=0.5)
    ax2.plot(grid, diff, color="k", label="CPC 3-5 minus CPC 1-2")
    for lab, res, y0, col in (
        ("raw", tests["raw"], 0.0, "#b83232"),
        ("adjusted for benchmarks", tests["adjusted_for_benchmarks"], -0.06, "#2b6cb0"),
    ):
        sig = res["significant"][level]
        span = float(np.ptp(diff)) or 1.0
        ax2.scatter(grid[sig], np.full(sig.sum(), diff.min() - 0.1 * span + y0 * span), s=8, color=col,
                    label=f"significant ({lab}, FWER 5 %)")  # fmt: skip
    ax2.set_xlabel("filtration scale (median pairwise distance = 1)")
    ax2.set_ylabel("difference")
    ax2.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
