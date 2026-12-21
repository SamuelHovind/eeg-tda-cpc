"""python -m eegtda.validation {run,chain} ... (Stage 8; see validation/stage.py)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m eegtda.validation")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="simulate cohorts matched to the pilot export; apply the rules")
    r.add_argument("export", type=Path, help="the masked pilot export folder")
    r.add_argument("--config", default="configs/default.yaml")
    r.add_argument("--rules", type=Path, default=Path("configs/validation_rules.yaml"))
    r.add_argument("--key", default=None, help="candidate to validate (default: the chosen one)")
    r.add_argument("--out", type=Path, default=None)
    r.add_argument("--jobs", type=int, default=1)
    r.add_argument("--n-sims", type=int, default=None, help="override the rules' n_sims (testing)")
    c = sub.add_parser("chain", help="plant rings / cliques in development windows, run Stage 9")
    c.add_argument("--config", required=True)
    c.add_argument("--scenario", nargs="+", default=["rings", "cliques", "none"])
    c.add_argument("--strength", type=float, default=4.0)
    c.add_argument("--subset", default="discovery")
    c.add_argument("--key", default=None,
                   help="candidate to plant into (default: the one the decisions name)")
    a = p.parse_args(argv)
    from eegtda.config import Config
    from eegtda.paths import Paths

    cfg = Config.load(a.config, allow_proposed=True)
    out = a.out if getattr(a, "out", None) else Paths.from_config(cfg).validation_dir
    if a.cmd == "run":
        from eegtda.validation.stage import run_validation

        rep = run_validation(cfg, a.export, out, a.rules, key=a.key, jobs=a.jobs, n_sims=a.n_sims)
        print(json.dumps({"checks": rep["checks"],
                          "recommendations": {k: v["value"] for k, v in rep["recommendations"].items()},
                          "mde_trend": rep["power"]["mde_trend"]}, indent=1))  # fmt: skip
        print(f"written to {out}")
    else:
        from eegtda.stats.stage import _plain
        from eegtda.validation.chain import chain_check

        res = [chain_check(cfg, s, strength_sd=a.strength, subset=a.subset, key=a.key)
               for s in a.scenario]
        out.mkdir(parents=True, exist_ok=True)
        (out / "chain.json").write_text(json.dumps(_plain(res), indent=1), encoding="utf-8")
        verdict = {True: "as expected", False: "NOT as expected", None: "inconclusive"}
        print(f"chain check on {res[0]['key']} ({res[0]['n']} patients)" if res else "")
        for r_ in res:
            print(
                f"{r_['scenario']}: primary p = {r_['primary']['p']:.4f}, incremental p = "
                f"{r_['incremental']['p']:.4f}, planted {r_['planted_by_group']} -> "
                f"{verdict[r_['as_expected']]} ({r_['expected']})"
            )
        print(f"written to {out / 'chain.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
