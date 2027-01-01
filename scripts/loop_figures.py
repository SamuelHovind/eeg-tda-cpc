#!/usr/bin/env python3
"""Figures of the loops per CPC group: mean persistence image, landscape and Betti-1 curve. Description only.

  python scripts/loop_figures.py results/export/study/cpc_test.json

Needs only numpy and matplotlib, and reads only the exported file, so it can be run outside the secure
side as well. Writes loops_coupling.png and loops_signal.png beside the file, or in --out.
Everything is the patient minus the patient's own surrogates: red means more loops than in the surrogates,
blue fewer. Groups with too few patients are not in the file. No difference between the figures is tested.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CURVE = {"coupling": "coupling, over the share of links included, minus surrogates", "signal": "signal, over the radius / median distance"}
AXIS = {"coupling": "share of links included", "signal": "radius / median distance"}


def groups(x: dict) -> dict[str, np.ndarray]:
    return {g: np.array(v["mean"], float) for g, v in x.items() if isinstance(v, dict) and "mean" in v}


def draw(rep: dict, part: str, plt):
    image, land, curve = rep["persistence_images"][part], rep["landscapes"][part], rep["betti1_curves"][CURVE[part]]
    images, layers, betti = groups(image), groups(land), groups(curve)
    if not images:
        return None
    if part == "signal":  # the curve of the surrogates is a separate entry
        other = groups(rep["betti1_curves"]["signal, linear surrogates"])
        betti = {g: v - other[g] for g, v in betti.items() if g in other}
    fig, ax = plt.subplots(3, len(images), figsize=(4 * len(images), 10), squeeze=False, constrained_layout=True)
    x, y = (np.r_[e, 2 * e[-1] - e[-2]] for e in (np.array(image["grid"]), np.array(image["grid_length"])))
    used = np.abs(np.array(list(images.values()))).max(axis=0) > 1e-3 * np.abs(np.array(list(images.values()))).max()
    top = max(np.abs(v).max() for v in images.values()) or 1.0
    for j, g in enumerate(images):
        m = ax[0, j].pcolormesh(x, y, images[g].T, cmap="RdBu_r", vmin=-top, vmax=top)
        ax[0, j].set(title=g, xlabel=f"birth ({AXIS[part]})", ylabel="length of the loop" if j == 0 else "",
                     xlim=(x[np.flatnonzero(used.any(1))[0]], x[np.flatnonzero(used.any(1))[-1] + 1]), ylim=(0, y[np.flatnonzero(used.any(0))[-1] + 1]))  # fmt: skip
        for i, v in enumerate(layers[g]):
            ax[1, j].plot(land["grid"], v, color=plt.cm.viridis(i / 5), label=f"layer {i + 1}")
        ax[2, j].plot(curve["grid"], betti[g], color="black")
        for a, words in ((ax[1, j], "landscape minus surrogates"), (ax[2, j], "open loops minus surrogates")):
            a.axhline(0, color="grey", lw=0.5)
            a.set(xlabel=AXIS[part], ylabel=words if j == 0 else "")
    for row, v in ((1, layers), (2, betti)):  # the same scale for every group
        lo, hi = min(a.min() for a in v.values()), max(a.max() for a in v.values())
        for a in ax[row]:
            a.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    ax[1, 0].legend(frameon=False, fontsize=8)
    fig.colorbar(m, ax=ax[0, :], label="loops per cell, minus surrogates")
    fig.suptitle(f"{part.capitalize()} part: mean per CPC group (description only)")
    return fig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rep, out = json.loads(a.file.read_text(encoding="utf-8")), a.out or a.file.parent
    out.mkdir(parents=True, exist_ok=True)
    for part in CURVE:
        fig = draw(rep, part, plt)
        if fig is None:
            print(f"{part}: every CPC group is too small")
            continue
        fig.savefig(out / f"loops_{part}.png", dpi=150)
        plt.close(fig)
        print(f"written: {out / f'loops_{part}.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
