"""One look for every figure: palette, ink, hairlines, titles, saving.

Static figures for a report, light surface. Colours (validated with the dataviz palette checks):
  * ranking families, fixed per entity in every plot: raw = blue, node residual = orange, residual
    shuffle = aqua (the three slots that stay apart for colour-blind readers even when all pairs
    meet, as in a scatter). The "+ distance" variant of a family keeps its colour and is drawn
    dashed or hollow, so identity never rests on colour alone; a legend is always present.
  * ordered outcome groups (CPC 1-2 / 3 / 4-5): one blue ramp, light to dark.
  * comparators and references (M0, surrogates as data): neutral grey.
Text is never in a series colour; gridlines and axes are solid hairlines.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from eegtda.stats.plot_data import num as num  # re-exported for the plot modules

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
BAND = "#f0f0f0"  # shaded regions (gate region, Bradley band)
NEUTRAL = "#8f8f8f"  # comparator / reference series

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
FAMILY_COLOR = {"raw": BLUE, "noderes": ORANGE, "residperm": AQUA}
GROUP_COLORS = ("#84b9f3", "#257de0", "#0f4a96")  # ordinal ramp, best outcome lightest

RANKINGS = ("raw", "noderes", "noderes_dist", "residperm", "residperm_dist")
RANKING_LABEL = {
    "raw": "Raw",
    "noderes": "Node residual",
    "noderes_dist": "Node residual + distance",
    "residperm": "Residual shuffle",
    "residperm_dist": "Residual shuffle + distance",
}
NULL_LABEL = {"own": "own null", "surr": "surrogate null"}
AGG_LABEL = {"win": "per window", "static": "patient mean"}
READOUT_LABEL = {"bars": "Bars above null", "auc": "Excess area", "maxpers": "Longest bar"}
AGG_MARKER = {"win": "o", "static": "s"}


def family(tag: str) -> str:
    return tag.replace("_dist", "")


def is_distance(tag: str) -> bool:
    return tag.endswith("_dist")


def _rc() -> dict:
    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Inter", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK_2,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "round",
        "savefig.dpi": 200,
        "savefig.facecolor": SURFACE,
        "pdf.fonttype": 42,
    }


@contextmanager
def style() -> Iterator[Any]:
    """matplotlib (Agg backend) with the project style; yields pyplot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with matplotlib.rc_context(_rc()):
        yield plt


def headline(fig: Any, title: str, subtitle: str = "") -> None:
    """Left-aligned title and a secondary-ink subtitle above the axes."""
    fig.text(0.01, 0.985, title, ha="left", va="top", fontsize=11, color=INK, weight="semibold")
    if subtitle:
        fig.text(0.01, 0.935, subtitle, ha="left", va="top", fontsize=8.5, color=INK_2, wrap=True)


def hgrid(ax: Any) -> None:
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def vgrid(ax: Any) -> None:
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def note(ax: Any, text: str) -> None:
    """A message in place of a panel whose data are missing or masked."""
    ax.text(0.5, 0.5, text, ha="center", va="center", color=INK_2, fontsize=9,
            transform=ax.transAxes, wrap=True)  # fmt: skip
    ax.set_xticks([])
    ax.set_yticks([])


def save(
    fig: Any, out_dir: Path, name: str, formats: tuple[str, ...] = ("png", "pdf")
) -> list[Path]:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = out_dir / f"{name}.{fmt}"
        fig.savefig(p, format=fmt)
        paths.append(p)
    plt.close(fig)
    return paths
