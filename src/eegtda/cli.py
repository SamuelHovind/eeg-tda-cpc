"""Command line interface: `eegtda stages | run | decisions | confirm`."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import yaml

from eegtda.config import Config
from eegtda.pipeline import PHASES, STAGES, run_stage


def _add_config(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument(
        "--allow-proposed",
        action="store_true",
        help="Use `proposed` values for unlocked decisions (pilot/dev runs only).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eegtda", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("stages", help="List pipeline stages")

    run = sub.add_parser("run", help="Run one stage")
    run.add_argument("stage", type=int)
    _add_config(run)
    run.add_argument("--patient", default=None, help="Run a single patient (per-patient stages)")
    run.add_argument("--subset", default="all", choices=["all", "pilot", "discovery", "confirmation"])
    run.add_argument("--jobs", type=int, default=1)

    dec = sub.add_parser("decisions", help="Inspect or lock design decisions")
    dsub = dec.add_subparsers(dest="dcmd", required=True)
    st = dsub.add_parser("status")
    _add_config(st)
    lock = dsub.add_parser("lock")
    lock.add_argument("name")
    lock.add_argument("value", help="YAML literal, e.g. 30, true, '[1, 5, 15]'")
    lock.add_argument("--rationale", required=True)
    _add_config(lock)

    conf = sub.add_parser("confirm", help="One-shot confirmation run (guarded)")
    _add_config(conf)
    return parser


def _warn_if_32bit() -> None:
    """A 32-bit Python can address about 2 GB: too little for Stages 1-3 on long recordings."""
    if sys.maxsize <= 2**32:
        print(
            "WARNING: this is a 32-bit Python; use a 64-bit Python 3.9+ (see README, Install).",
            file=sys.stderr,
        )


def main(argv: Sequence[str] | None = None) -> int:
    _warn_if_32bit()
    args = build_parser().parse_args(argv)

    if args.cmd == "stages":
        for phase, label in PHASES.items():
            print(f"{phase} ({label})")
            for s in (s for s in STAGES if s.phase == phase):
                kind = "per-patient" if s.per_patient else "global"
                blind = "blind" if s.outcome_blind else "outcome-linked"
                print(f"  {s.id:>2}  {s.name:<22} {kind:<12} {blind:<15} {s.summary}")
        return 0

    cfg = Config.load(args.config, allow_proposed=args.allow_proposed)

    if args.cmd == "run":
        run_stage(args.stage, cfg, patient_id=args.patient, subset=args.subset, n_jobs=args.jobs)
    elif args.cmd == "decisions":
        if args.dcmd == "status":
            for row in cfg.decisions.status():
                mark = "LOCKED  " if row["locked"] else "unlocked"
                shown = row["value"] if row["locked"] else f"(proposed: {row['proposed']})"
                print(f"[{mark}] stage {row['stage']:>2}  {row['name']:<38} {shown}")
        else:
            cfg.decisions.lock(args.name, yaml.safe_load(args.value), args.rationale)
            print(f"Locked {args.name}.")
    elif args.cmd == "confirm":
        from eegtda.stats.stage import run_confirmation

        run_confirmation(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
