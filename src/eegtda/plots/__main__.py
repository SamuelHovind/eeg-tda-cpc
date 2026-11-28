"""Draw the core plots from aggregate files (works outside the secure side).

    python -m eegtda.plots pilot results/export/pilot [--rules configs/pilot_rules.yaml] [--out DIR]
    python -m eegtda.plots stats results/stats/discovery/plot_data.json [--out DIR]

Default output: results/.../plots/pilot next to the export folder, or a plots/ folder next to the
plot-data file. PNG and PDF of every plot whose data are present; the rest are listed as skipped.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _default_out(kind: str, src: Path) -> Path:
    if kind == "pilot":
        # results/export/pilot -> results/plots/pilot
        base = src.parent.parent if src.parent.name == "export" else src.parent
        return base / "plots" / "pilot"
    return src.parent / "plots"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m eegtda.plots", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="kind", required=True)
    pp = sub.add_parser("pilot", help="core Stage 7 plots from the pilot export folder")
    pp.add_argument("source", type=Path, help="folder with pilot_report.json and decide_trace.json")
    pp.add_argument("--rules", type=Path, default=Path("configs/pilot_rules.yaml"))
    pp.add_argument("--out", type=Path)
    ps = sub.add_parser("stats", help="core Stage 9 plots from a plot_data.json")
    ps.add_argument("source", type=Path, help="plot_data.json written by Stage 9")
    ps.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    out = a.out or _default_out(a.kind, a.source)
    if a.kind == "pilot":
        from eegtda.plots.pilot import draw_all

        res = draw_all(a.source, out, a.rules if a.rules.exists() else None)
    else:
        from eegtda.plots.stats import draw_all as draw_stats

        res = draw_stats(a.source, out)
    for f in res["written"]:
        print(f"wrote {f}")
    for name, why in res["skipped"].items():
        print(f"skipped {name}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
