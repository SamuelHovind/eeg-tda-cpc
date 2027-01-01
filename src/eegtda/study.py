"""The whole study in two commands, with every rule fixed in advance.

  python -m eegtda.study --config configs/viking.yaml --jobs 2      part 1: reads no CPC
  python -m eegtda.study --config configs/viking.yaml --cpc         part 2: the CPC test, once

Part 1: checks (preflight) -> Stage 0 (choose files and patients) -> 1 (clean the signal) -> 2 (usable
minutes) -> recording length chosen by rule -> 3 (networks, clean pieces) -> 4 (loops) -> Milestone 1:
which measures go on -> flow table -> export.
Part 2: tests exactly those measures (cpc_test.py). A finished test cannot be run again, and part 1
cannot be run again after it.

Stopping is safe: give the same command again, finished patients are kept. `--status` shows where it is.
After a change of code or settings, use a new, empty output folder (`paths` in the config).
A patient stopped by a program error is tried again by the same command. The recording length waits while
more than 1 % are stopped, and the CPC test while any is, unless --accept-failed says that they stay out.

results/export/study/ is the only folder meant to leave the secure side. Read it first.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from eegtda import checks, cpc_test, milestone1, preflight
from eegtda.cohort import data_use, reporting
from eegtda.cohort.metadata import eligible_ids, index_recordings
from eegtda.config import Config
from eegtda.export import ExportRefused, check, identifiers, mask
from eegtda.paths import Paths
from eegtda.pipeline import count_done, failed_ids, run_stage, unfinished
from eegtda.utils.files import only_one, whole
from eegtda.utils.outcome_guard import outcome_blind

PER_PATIENT = (1, 2, 3, 4)


def _json(f: Path, x: Any) -> None:
    with whole(f) as out:
        out.write(json.dumps(x, indent=1, default=float).encode())


def _read(f: Path) -> Any:
    return json.loads(f.read_text(encoding="utf-8"))


def _rules(config: str | Path) -> dict:
    return yaml.safe_load((Path(config).parent / "m1_rules.yaml").read_text(encoding="utf-8"))


def _load(config: str | Path, limit: int | None = None) -> Config:
    """The config, with the recording length chosen for this output folder if there is one. A test run
    with `limit` patients has output folders of its own (`..._test`)."""
    cfg = Config.load(config)
    if limit:
        own = {k: f"{str(v).rstrip(chr(47))}_test" for k, v in dataclasses.asdict(cfg.paths).items()}
        cfg = dataclasses.replace(cfg, paths=dataclasses.replace(cfg.paths, **own), limit=limit)
    f = Paths.from_config(cfg).results / "study" / "minutes.json"
    return dataclasses.replace(cfg, analysis_minutes=_read(f)["minutes"]) if f.exists() else cfg


def fingerprint(config: str | Path, cfg: Config) -> str:
    """Hash of the code and the settings. File locations and the chosen length are left out."""
    h, root = hashlib.sha256(), Path(__file__).parent
    for f in sorted(root.rglob("*.py")):
        h.update(f.relative_to(root).as_posix().encode() + f.read_bytes().replace(b"\r\n", b"\n"))
    c = dataclasses.asdict(cfg)
    c.pop("root"), c.pop("paths"), c.pop("analysis_minutes"), c.pop("limit"), c["dataset"].pop("metadata_csv"), c["dataset"].pop("data_dir")
    h.update(json.dumps([c, _rules(config)], sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def choose_minutes(cfg: Config, rules: dict) -> None:
    """The recording length every patient contributes: the longest that keeps `keep_share` of the
    patients who have `base` usable minutes. Chosen once."""
    f = Paths.from_config(cfg).results / "study" / "minutes.json"
    if f.exists():
        return
    mr = rules["minutes"]
    with outcome_blind():
        best = milestone1.longest_minutes(milestone1.minutes_table(cfg, eligible_ids(cfg)), int(mr["base"]), float(mr["keep_share"]))
    _json(f, {"minutes": best})
    print(f"recording length: {best} minutes per patient")


def same_patients(cfg: Config) -> bool:
    """Whether Stage 0 selected the same patients and files as at the first start in this output folder."""
    f = Paths.from_config(cfg).results / "study" / "patient_set.json"
    rec = index_recordings(cfg)
    now = hashlib.sha256("\n".join([*eligible_ids(cfg), "", *sorted(rec.loc[rec["analysed"], "recording_id"].astype(str))]).encode()).hexdigest()
    if not f.exists():
        _json(f, {"sha256": now})
    if _read(f)["sha256"] == now:
        return True
    print("STOP: the metadata or files give another set of patients than when this output folder was started. Check "
          "that all files can be reached and give the command again, or use new, empty output folders.")  # fmt: skip
    return False


def export(config: str, cfg: Config) -> None:
    """Masked, checked copies of the results in results/export/study/."""
    paths = Paths.from_config(cfg)
    src, ids = paths.results / "study", identifiers(cfg)
    use, m1 = _read(src / "data_use.json"), _read(src / "milestone1.json")
    m1.pop("minutes", None)  # patients per recording length: could be subtracted from the other counts
    m1 = mask(m1)
    cpc = mask(_read(src / "cpc_test.json")) if (src / "cpc_test.json").exists() else None
    summary = milestone1.table(m1) + ["", *(cpc_test.table(cpc, m1) if cpc else ["CPC test: not run yet (--cpc)"])]
    data = [line for k, title in (("selection", "1. WHAT WAS SELECTED"), ("processing", "2. WHAT WAS USED"),
                                  ("checks", "3. CHECKS TO READ BEFORE THE CPC TEST (docs, 2)"),
                                  ("more", "4. OTHER MINUTES AND DAYS, not used (rounded to 5)")) for line in data_use.table(use[k], title)]  # fmt: skip
    settings = {"code_and_settings": fingerprint(config, cfg), "analysis_minutes": f"{cfg.analysis_minutes} min",
                "patients_stopped_by_a_program_error": len(failed_ids(cfg)), "packages": _packages()}  # fmt: skip
    text = {"summary.txt": "\n".join(summary) + "\n", "data_use.txt": "\n".join(data) + "\n",
            "milestone1.json": json.dumps(m1, indent=1), "settings.json": json.dumps(mask(settings), indent=1),
            "cohort_flow.csv": (src / "cohort_flow.csv").read_text(encoding="utf-8")}  # fmt: skip
    if cpc:
        text["cpc_test.json"] = json.dumps(cpc, indent=1)
    for name, x in (("milestone1", m1), ("cpc_test", cpc), ("summary", summary), ("data_use", data)):
        check(x, ids, name)  # the other files hold no free text
    out = paths.results / "export" / "study"
    for name, t in text.items():
        with whole(out / name) as f:
            f.write(t.encode("utf-8"))
    print(text["data_use.txt"] + "\n" + text["summary.txt"])
    print(f"for export (read it first): {out}" if not cfg.limit else "TEST RUN: do not take these files out; delete the `_test` folders.")


def _packages() -> str:
    from importlib.metadata import version

    return ", ".join(f"{p} {version(p)}" for p in ("numpy", "scipy", "scikit-learn", "pandas", "ripser"))


def _same_version(config: str, cfg: Config) -> bool:
    f, now = Paths.from_config(cfg).results / "study" / "code.json", fingerprint(config, cfg)
    if not f.exists():
        _json(f, {"started_with": now})
    if _read(f)["started_with"] == now:
        return True
    print("STOP: the code or settings changed since this output folder was started. Use a new, empty output "
          "folder (paths in the config), or put the old version back.")  # fmt: skip
    return False


def blind_part(config: str, jobs: int, limit: int | None = None, accept_failed: bool = False) -> int:
    cfg, rules = _load(config, limit), _rules(config)
    study = Paths.from_config(cfg).results / "study"
    if (study / "cpc_test.lock.json").exists():
        print("STOP: the CPC test has been started for this output folder; part 1 can no longer be run again.")
        return 1
    if preflight.main(cfg=cfg) or not _same_version(config, cfg):
        return 1
    for f in ("milestone1.json", "data_use.json"):  # until part 1 has finished again there is no CPC test
        (study / f).unlink(missing_ok=True)
    run_stage(0, cfg)
    if not same_patients(cfg):
        return 1
    print("\n".join(data_use.table(data_use.selection(cfg), "WHAT IS SELECTED")))
    for s in PER_PATIENT:
        if s == 3:
            n = len(failed_ids(cfg))
            if n > 0.01 * len(eligible_ids(cfg)) and not accept_failed and cfg.analysis_minutes is None:
                print(f"STOP: {'<5' if n < 5 else n} patient(s) were stopped by a program error (results/failures/), too many to "
                      "choose the recording length. Give the same command again; if it stays, add --accept-failed.")  # fmt: skip
                return 1
            print(data_use.flat_warning(cfg), flush=True)
            choose_minutes(cfg, rules)
            cfg = _load(config, limit)
        run_stage(s, cfg, n_jobs=jobs, resume=True)
    with outcome_blind():
        most = float(rules["population_suppression_max"])
        _json(study / "data_use.json", {"selection": data_use.selection(cfg), "processing": data_use.processing(cfg, most),
                                        "checks": {"patients": checks.before_the_test(cfg, most)}, "more": checks.minutes_and_days(cfg, most)})  # fmt: skip
        milestone1.run(cfg, rules)
        ps = milestone1.load(cfg, eligible_ids(cfg))
        later = {"with enough usable minutes": [p["id"] for p in ps],
                 "analysed (not mostly suppressed)": [p["id"] for p in milestone1.population(ps, rules)]}  # fmt: skip
    reporting.flow_table(cfg, later)  # patients per CPC group; no measure
    export(config, cfg)
    n = len(failed_ids(cfg))
    if n:
        print(f"NOT FINISHED: {'<5' if n < 5 else n} patient(s) were stopped by a program error (results/failures/). "
              "Give the same command again to try them once more.")  # fmt: skip
    return 0


def cpc_part(config: str, accept_failed: bool = False) -> int:
    cfg, rules = _load(config), _rules(config)
    d = Paths.from_config(cfg).results / "study"
    lock = d / "cpc_test.lock.json"
    if not (d / "milestone1.json").exists() or not (d / "cohort_flow.csv").exists():
        print("STOP: run part 1 first (the same command without --cpc)")
        return 1
    if not _same_version(config, cfg):
        return 1
    if unfinished(cfg):
        print("STOP: part 1 has not finished for every patient. Give the same command without --cpc.")
        return 1
    if failed_ids(cfg) and not accept_failed:
        print("STOP: some patients were stopped by a program error. Run part 1 again to try them once more, or add "
              "--accept-failed to leave them out.")  # fmt: skip
        return 1
    state = _read(lock) if lock.exists() else {"attempts": 0}
    if state.get("completed"):
        print(f"STOP: the CPC test has been run (results: {d}). It is run once.")
        return 1
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    state = {"attempts": state["attempts"] + 1, "started": now, "completed": False}
    _json(lock, state)  # an attempt that crashed gave no result and may be repeated; attempts are counted
    m1 = _read(d / "milestone1.json")
    more = tuple(k for k, v in m1["exploratory"].items() if v["goes_on"])
    _json(d / "cpc_test.json", {**cpc_test.run(cfg, rules, m1["goes_on"], more),
                                "attempt_number": f"attempt {state['attempts']}"})  # fmt: skip
    _json(lock, {**state, "completed": True})
    export(config, cfg)
    return 0


def status(config: str, limit: int | None = None) -> int:
    cfg = _load(config, limit)
    paths = Paths.from_config(cfg)
    n = len(eligible_ids(cfg)) if paths.patients_table.exists() else 0
    print(f"Stage 0: {'done, ' + str(n) + ' patients to analyse' if n else 'not done'}")
    for s in PER_PATIENT:
        print(f"Stage {s}: {count_done(cfg, s)} of {n} patients")
    d = paths.results / "study"
    if n and count_done(cfg, 1):
        print(data_use.flat_warning(cfg) or "electrodes without signal from start to end: none so far")
    print(f"recording length chosen: {cfg.analysis_minutes is not None}")
    print(f"part 1 finished: {(d / 'milestone1.json').exists()}; stopped by a program error: {len(failed_ids(cfg))}")
    print(f"CPC test done: {(d / 'cpc_test.json').exists()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eegtda.study", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--config", default="configs/viking.yaml")
    ap.add_argument("--jobs", type=int, default=1, help="patients at the same time (about 2 GB of memory each)")
    ap.add_argument("--cpc", action="store_true", help="the CPC test, after part 1; runs once")
    ap.add_argument("--accept-failed", action="store_true", help="go on without the patients stopped by a program error")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--export", action="store_true", help="only write results/export/study/ again")
    ap.add_argument("--limit", type=int, metavar="N", help="test run with N patients in folders of its own (..._test); no CPC test")
    a = ap.parse_args(argv)
    if a.limit is not None and (a.limit < 1 or a.cpc):
        ap.error("--limit needs at least 1 patient and cannot be combined with --cpc")
    if a.status:
        return status(a.config, a.limit)
    lock = only_one(Paths.from_config(_load(a.config, a.limit)).results / "study" / "running.lock")
    if lock is None:
        print("STOP: the study is already running in this output folder. See how far it is with --status.")
        return 1
    try:
        if a.export:
            export(a.config, _load(a.config, a.limit))
            return 0
        return cpc_part(a.config, a.accept_failed) if a.cpc else blind_part(a.config, a.jobs, a.limit, a.accept_failed)
    except ExportRefused as e:
        print(f"STOP: the export was refused ({e}). Nothing was written to the export folder.")
        return 1
    finally:
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
