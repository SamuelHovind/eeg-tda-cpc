"""Masked copy of the Stage 9 results that may leave the secure side.

    python -m eegtda.stats.export --config configs/local.yaml --subset discovery

Reads results/stats/<subset>/ (results.json, plot_data.json) and writes
results/export/stats/<subset>/ with MANIFEST.txt (SHA-256). Same rules as the pilot export
(pilot/export.py): counts 1-4 become "<5", a part resting on fewer than 5 patients loses every
number in it, and nothing is written if a patient or recording ID, a file name, a date or a clock
time appears.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.pilot.export import ExportRefused, check, identifiers, mask

FILES = ("results.json", "plot_data.json")


def export(cfg: Config, subset: str) -> Path:
    paths = Paths.from_config(cfg)
    src, out = paths.stats_dir / subset, paths.results / "export" / "stats" / subset
    if not (src / "results.json").exists():
        raise ExportRefused(f"{src / 'results.json'} not found: run Stage 9 first")
    ids = identifiers(cfg)
    texts = {}
    for f in FILES:
        if (src / f).exists():
            m = mask(json.loads((src / f).read_text(encoding="utf-8")))
            check(m, ids, f)
            texts[f] = json.dumps(m, indent=1)
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for f, text in texts.items():
        (out / f).write_text(text, encoding="utf-8")
        lines.append(f"{hashlib.sha256(text.encode('utf-8')).hexdigest()}  {f}")
    (out / "MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--subset", choices=("discovery", "confirmation"), default="discovery")
    p.add_argument("--allow-proposed", action="store_true")
    a = p.parse_args(argv)
    cfg = Config.load(a.config, allow_proposed=a.allow_proposed)
    print(f"wrote {export(cfg, a.subset)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
