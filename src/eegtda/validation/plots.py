"""Stage 8 plots: rejection rates by scenario against the calibration band, and the power curve."""

from __future__ import annotations

import math
from pathlib import Path

from eegtda.plots.style import (
    AXIS,
    BAND,
    BLUE,
    INK_2,
    NEUTRAL,
    SURFACE,
    headline,
    hgrid,
    save,
    style,
    vgrid,
)


def error_rates(report: dict, band: list[float], out: Path) -> list[Path]:
    from matplotlib.lines import Line2D

    cal = report["calibration"]
    rows = [(f"{scen}: {test}", cal[scen][key], must)
            for scen, tests in (("null", (("primary", "trend", True), ("incremental", "incremental", True))),
                                ("nuisance", (("primary", "trend", True), ("incremental", "incremental", True))),
                                ("classical", (("primary", "trend", False), ("incremental", "incremental", True))))
            for test, key, must in tests]  # fmt: skip
    perm = {"null": report.get("lr_permutation_null"),
            **{s: cal[s].get("incremental_permutation_lr") for s in ("nuisance", "classical")}}  # fmt: skip
    for scen, r in perm.items():
        if r:  # the permutation LR Stage 9 will use, right under the asymptotic row
            i = [k for k, row in enumerate(rows) if row[0] == f"{scen}: incremental"][0]
            rows.insert(i + 1, (f"{scen}: incremental (perm. LR)", r, True))
    rc = report.get("residual_confounding")
    if rc:
        rows.append((f"latent {rc['comparator']}: incremental", rc["incremental"], False))
    with style() as plt:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        fig.subplots_adjust(left=0.30, right=0.97, top=0.80, bottom=0.2)
        ax.axvspan(band[0], band[1], color=BAND, lw=0, zorder=0)
        ax.axvline(0.05, color=AXIS, lw=0.8)
        for i, (_label, r, must) in enumerate(rows):
            y = len(rows) - 1 - i
            if math.isfinite(r["rate"]):
                ax.plot(
                    [r["ci_low"], r["ci_high"]], [y, y], color=BLUE if must else NEUTRAL, lw=1.4
                )
                ax.scatter([r["rate"]], [y], s=40, zorder=3, color=BLUE if must else SURFACE,
                           edgecolors=BLUE if must else NEUTRAL, linewidths=1.4)  # fmt: skip
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows][::-1])
        ax.set_xlim(
            0,
            max(0.12, max(r[1]["ci_high"] for r in rows if math.isfinite(r[1]["ci_high"])) * 1.05),
        )
        ax.set_xlabel("Rejection rate at alpha 0.05, 95 % CI")
        vgrid(ax)
        fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", label="must stay in the band"),
                            Line2D([], [], color=NEUTRAL, marker="o", mfc=SURFACE,
                                   label="may reject (through the readout, or a comparator measured with error)")],
                   loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))  # fmt: skip
        headline(fig, "Do the Stage 9 tests hold their level?",
                 f"Simulated cohorts matched to the pilot ({report['n']} patients, reliability "
                 f"{report['reliability']:.2f}). Shaded: {band[0]:.1%}-{band[1]:.1%}.")  # fmt: skip
        return save(fig, out, "stage8_error_rates")


def power_curve(report: dict, out: Path) -> list[Path]:
    p = report["power"]
    with style() as plt:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        fig.subplots_adjust(left=0.12, right=0.97, top=0.80, bottom=0.14)
        ax.axhline(0.8, color=AXIS, lw=0.8)
        ax.axhline(0.05, color=AXIS, lw=0.8)
        ax.plot(p["sizes"], p["trend"], color=BLUE, marker="o", label="primary trend test")
        ax.plot(
            p["sizes"],
            p["incremental"],
            color=NEUTRAL,
            marker="s",
            ls="--",
            label="incremental value",
        )
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Effect of the readout's unique part (log-odds per SD)")
        ax.set_ylabel("Power")
        ax.legend(loc="lower right")
        hgrid(ax)
        m = p.get("mde_trend")
        headline(fig, "How large an effect can the confirmation half detect?",
                 f"{report['n']} patients ({', '.join(f'{k} {v}' for k, v in report['groups'].items())}). "
                 f"80 % power from effect {m:.2f}." if m is not None else "80 % power not reached.")  # fmt: skip
        ax.text(0.01, 0.82, "80 %", transform=ax.get_yaxis_transform(), color=INK_2, fontsize=8)
        return save(fig, out, "stage8_power")
