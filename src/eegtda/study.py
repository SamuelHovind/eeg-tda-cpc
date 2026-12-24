"""The whole study in two commands, with every rule fixed in advance (2026-12-23).

  python -m eegtda.study --config configs/viking.yaml --jobs 8          outcome-blind part
  python -m eegtda.study --config configs/viking.yaml --cpc             the CPC test, once

Part 1:
  preflight -> Stage 0 (cohort) -> 1 (clean signal) -> 2 (usable minutes) -> recording length
  chosen by rule and locked -> 3 (coupling networks, signal segments) -> 4 (loops) -> Milestone 1
  on the pilot, on all other patients, and on everyone -> decision which measures go on -> export
Part 2 tests exactly the measures in that decision against CPC (cpc_test.py). It runs once: a second
run after a completed one is refused.

Stopping and restarting is safe: finished patients are skipped (results/progress/), so give the same
command again. `--status` shows where it is. After changing code or settings, start with an empty
output folder.

Decision (configs/m1_rules.yaml): a measure goes on if it passes every gate in the main group (all
patients outside the pilot) and the pilot does not contradict it (coupling measurable and calibrated,
measure reliable). `unique` cannot be judged with few patients, so it needs min_patients_unique; if
the main group is smaller than that, everyone together is the main group.

Everything meant to leave the secure side is in results/export/study/: masked counts (1-4 as "<5"),
checked for patient or recording IDs, file names, dates and times. Read it before exporting.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from eegtda import cpc_test, milestone1, preflight
from eegtda.cohort import data_use
from eegtda.cohort.split import load_patient_ids
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.pilot.export import ExportRefused, check, identifiers, mask
from eegtda.pipeline import count_done, run_stage
from eegtda.utils.logging import get_logger
from eegtda.utils.outcome_guard import outcome_blind

log = get_logger("study")
PER_PATIENT = (1, 2, 3, 4)


def _json(f: Path, x: Any) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(x, indent=1, default=float), encoding="utf-8")


def _read(f: Path) -> Any:
    return json.loads(f.read_text(encoding="utf-8"))


def _rules(config: str | Path) -> dict:
    return yaml.safe_load((Path(config).parent / "m1_rules.yaml").read_text(encoding="utf-8"))


def _load(config: str | Path) -> Config:
    """The config, with the locked recording length kept in the output folder, never in configs/:
    a trial run must not leave a lock behind in the code."""
    cfg = Config.load(config, allow_proposed=True)
    d = Paths.from_config(cfg).results / "study"
    d.mkdir(parents=True, exist_ok=True)
    return Config.load(config, allow_proposed=True, locked_path=d / "decisions.locked.yaml")


def fingerprint(cfg: Config) -> dict[str, Any]:
    """What was run: hash of the code, hash of code and settings (file locations left out), and the
    main decision values."""
    h = hashlib.sha256()
    root = Path(__file__).parent
    for f in sorted(root.rglob("*.py")):
        h.update(f.relative_to(root).as_posix().encode() + f.read_bytes().replace(b"\r\n", b"\n"))
    both = h.copy()
    c = dataclasses.asdict(dataclasses.replace(cfg, decisions=None))  # type: ignore[arg-type]
    c.pop("root"), c.pop("paths"), c["dataset"].pop("metadata_csv"), c["dataset"].pop("data_dir")
    both.update(json.dumps(c, sort_keys=True, default=str).encode())
    for name in ("m1_rules.yaml", "decisions.yaml"):
        both.update((cfg.decisions.spec_path.parent / name).read_bytes().replace(b"\r\n", b"\n"))
    return {"code": h.hexdigest()[:16], "code_and_settings": both.hexdigest()[:16],
            "analysis_minutes": f"{float(cfg.decisions.get('analysis_minutes')):g} min",
            "reference": str(cfg.decisions.get("reference")), "band": str(cfg.decisions.get("band"))}  # fmt: skip


def lock_minutes(cfg: Config, rules: dict) -> int:
    """The recording length every patient contributes, from the Stage 2 tables (no outcomes):
    the longest that keeps `keep_share` of the patients who have `base` usable minutes."""
    if cfg.decisions.is_locked("analysis_minutes"):
        return int(cfg.decisions.get("analysis_minutes"))
    mr = rules["minutes"]
    with outcome_blind():
        tab = milestone1.minutes_table(cfg, load_patient_ids(cfg, "all"))
        best = milestone1.longest_minutes(tab, int(mr["base"]), float(mr["keep_share"]))
    n0, n1 = tab[f"{mr['base']}_min"]["n"], tab[f"{best}_min"]["n"]
    cfg.decisions.lock("analysis_minutes", best, f"Rule in m1_rules.yaml: {best} minutes keeps {n1} of the {n0} "
                       f"patients with {mr['base']} usable minutes (limit {mr['keep_share']:.0%}).")  # fmt: skip
    print(f"recording length: {best} minutes per patient (locked)")
    return best


def decide(pilot: dict, main: dict, main_name: str, judged: tuple[str, ...] = milestone1.CANDIDATES,
           judged_signal: tuple[str, ...] = milestone1.JUDGED) -> dict[str, Any]:  # fmt: skip
    """Which measures go on to the CPC test. Reads the two Milestone 1 reports only."""
    def one(rep: dict, name: str) -> dict:
        if name in cpc_test.SIGNAL:
            return rep.get("signal", {}).get("measures", {}).get(name.replace("signal_", "", 1), {})
        return rep.get("readouts", {}).get(name, {})

    ok = lambda rep, k: bool(rep.get(k, {}).get("pass"))  # noqa: E731
    go, expl, why = [], [], {}
    signal = [f"signal_{c}" for c in judged_signal]
    for name in (*milestone1.CANDIDATES, *signal):
        coupling = name not in signal
        gm, gp = one(main, name).get("gates", {}), one(pilot, name).get("gates", {})
        reasons = []
        if coupling:
            for rep, who in ((main, main_name), (pilot, "pilot")):
                reasons += [f"coupling not {k} ({who})" for k in ("measurable", "calibrated") if not ok(rep, k)]
        reasons += [f"not reliable ({who})" for g, who in ((gm, main_name), (gp, "pilot")) if g.get("reliable") is not True]
        blocked = bool(reasons)
        if gm.get("unique") is not True and gm.get("reliable") is True:
            reasons.append("uniqueness not judged: too few patients" if gm.get("unique") == "too few patients"
                           else f"not unique ({main_name})")  # fmt: skip
        if coupling and name not in judged:
            reasons.append("reported only, by the rules")
        if not reasons:
            go.append(name)
        elif not blocked:
            expl.append(name)
        why[name] = "goes on to the CPC test" if not reasons else "stops: " + "; ".join(reasons)
        if not reasons and one(main, name).get("beyond_cliques") is False:
            why[name] += (" (as structure of the network, not loops specifically: not shown to be unique once "
                          "the numbers of triangles and 4-cliques are added)")
        calm = one(main, name).get("reliability_little_suppression")
        if not reasons and calm is not None and not calm >= 0.5:  # also when it could not be judged
            why[name] += " (not shown to be repeatable in patients with little suppression: may only reflect bursts)"
    parts = {"coupling": any(n in go for n in milestone1.CANDIDATES), "signal": any(n in go for n in signal)}
    return {"main_group": main_name, "measures": go, "exploratory": expl, "reasons": why,
            "gives_reliable_information_ordinary_measures_do_not": parts}  # fmt: skip


def _summary(cfg: Config, dec: dict, cpc: dict | None) -> list[str]:
    word = {True: "yes", False: "not shown"}
    parts = dec["gives_reliable_information_ordinary_measures_do_not"]
    out = ["Do topological EEG measures give reliable information that ordinary measures do not?",
           f"  coupling between electrodes: {word[parts['coupling']]}",
           f"  shape of the signal:         {word[parts['signal']]}",
           f"  judged on: {dec['main_group']}, supported by the pilot"]  # fmt: skip
    out += [f"  {k}: {v}" for k, v in dec["reasons"].items()]
    return out + ([""] + cpc_test.table(cpc) if cpc else ["", "CPC test: not run yet (--cpc)"])


def export(cfg: Config) -> Path:
    """Masked, checked copies of the reports in results/export/study/."""
    paths = Paths.from_config(cfg)
    src, out, ids = paths.results, paths.results / "export" / "study", identifiers(cfg)
    files = {f"m1_{s}": src / "milestone1" / f"m1_report_{s}.json" for s in ("pilot", "replication", "all")}
    files.update(data_use=src / "study" / "data_use.json", decision=src / "study" / "decision.json", cpc_test=src / "study" / "cpc_test.json")
    text: dict[str, str] = {}
    for name, f in files.items():
        if f.exists():
            m = mask(_read(f))
            check(m, ids, name)
            text[f"{name}.json"] = json.dumps(m, indent=1)
    dec, c = _read(files["decision"]), files["cpc_test"]
    lines = _summary(cfg, dec, mask(_read(c)) if c.exists() else None)
    check(lines, ids, "summary")
    if files["data_use"].exists():
        use = _read(files["data_use"])
        text["data_use.txt"] = "\n".join(data_use.table(use["selection"], "1. WHAT WAS SELECTED")
                                         + data_use.table(use["processing"], "2. WHAT WAS USED")) + "\n"  # fmt: skip
        check([text["data_use.txt"]], ids, "data use")
    text["summary.txt"] = "\n".join(lines) + "\n"
    fp = fingerprint(cfg)
    fp["earlier_versions"] = _read(src / "study" / "code.json").get("earlier_versions", [])
    text["settings.json"] = json.dumps(fp, indent=1)
    # the settings and the flow table hold no free text; a short numeric ID would match a count or hash
    flow = src / "cohort_flow.csv"  # masked by Stage 0
    if flow.exists():
        text["cohort_flow.csv"] = flow.read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    for name, t in text.items():
        (out / name).write_text(t, encoding="utf-8")
    (out / "MANIFEST.txt").write_text("".join(f"{hashlib.sha256(t.encode()).hexdigest()}  {n}\n" for n, t in text.items()),
                                      encoding="utf-8")  # fmt: skip
    print(text.get("data_use.txt", "") + "\n" + "\n".join(lines))
    print(f"for export (read it first): {out}")
    return out


def _new_version(paths: Paths, fp: str) -> bool:
    """Continue an output folder with changed code: keep Stages 0-3 and the coupling readouts of
    Stage 4, redo the rest. Only before the CPC test. The old reports are moved, never deleted, and
    the export says whether they existed, so the change stays visible."""
    d = paths.results / "study"
    if (d / "cpc_test.lock.json").exists():
        print("STOP: the CPC test was started with the earlier version; the method can no longer be changed.")
        return False
    old = _read(d / "code.json")
    k = 1
    while (paths.results / f"earlier_version_{k}").exists():
        k += 1
    dst = paths.results / f"earlier_version_{k}"
    dst.mkdir(parents=True)
    finished = (d / "decision.json").exists()
    for f in (paths.results / "milestone1", paths.results / "export" / "study", d / "decision.json", d / "data_use.json"):
        if f.exists():
            shutil.move(str(f), str(dst / f.name))
    done = paths.results / "progress" / "stage4"
    if done.exists():
        shutil.move(str(done), str(dst / "stage4_done"))
    _json(d / "code.json", {"started_with": fp, "earlier_versions": [*old.get("earlier_versions", []),
          {"code_and_settings": old["started_with"], "blind_part_had_finished": finished}]})  # fmt: skip
    print("continuing with the new version: Stages 0-3 are kept, Stage 4 and the checks are redone")
    return True


def blind_part(config: str, jobs: int, new_version: bool = False) -> int:
    cfg, rules = _load(config), _rules(config)
    paths = Paths.from_config(cfg)
    if preflight.main(cfg=cfg):
        return 1
    fp_file, fp = paths.results / "study" / "code.json", fingerprint(cfg)["code_and_settings"]
    if fp_file.exists() and _read(fp_file)["started_with"] != fp:
        if not new_version:
            print("STOP: the code or settings changed since this output folder was started. Use an empty output "
                  "folder (paths in the config), put the old version back, or, if the change is intended, "
                  "add --new-version.")  # fmt: skip
            return 1
        if not _new_version(paths, fp):
            return 1
    if not fp_file.exists():
        _json(fp_file, {"started_with": fp})
    run_stage(0, cfg)
    print("\n".join(data_use.table(data_use.selection(cfg), "WHAT IS SELECTED")))
    for s in PER_PATIENT:
        if s == 3:
            lock_minutes(cfg, rules)
        run_stage(s, cfg, n_jobs=jobs, resume=True)
    with outcome_blind():
        _json(paths.results / "study" / "data_use.json",
              {"selection": data_use.selection(cfg),
               "processing": data_use.processing(cfg, float(rules["population_suppression_max"]))})  # fmt: skip
    run_stage(0, cfg)  # again: the flow table can now count the patients with enough usable minutes
    for subset in ("pilot", "replication", "all"):
        milestone1.main(["--config", str(config), "--subset", subset], cfg=cfg)
    rep = {s: _read(paths.results / "milestone1" / f"m1_report_{s}.json") for s in ("pilot", "replication", "all")}
    enough = rep["replication"]["enough_patients_for_unique"]
    main_name = "replication" if enough else "all"
    _json(paths.results / "study" / "decision.json",
          decide(rep["pilot"], rep[main_name], "patients outside the pilot" if enough else "all patients",
                 milestone1.judged_coupling(rules), milestone1.judged_signal(rules)))  # fmt: skip
    export(cfg)
    return 0


def cpc_part(config: str) -> int:
    cfg, rules = _load(config), _rules(config)
    d = Paths.from_config(cfg).results / "study"
    dec, lock = d / "decision.json", d / "cpc_test.lock.json"
    if not dec.exists():
        print("STOP: run the outcome-blind part first (the same command without --cpc)")
        return 1
    if _read(d / "code.json")["started_with"] != fingerprint(cfg)["code_and_settings"]:
        print("STOP: the code or settings changed since the outcome-blind part")
        return 1
    state = _read(lock) if lock.exists() else {"attempts": 0}
    if state.get("completed"):
        print(f"STOP: the CPC test has been run (results: {d}). It is run once.")
        return 1
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    state = {"attempts": state["attempts"] + 1, "started": now, "completed": False}
    _json(lock, state)  # an attempt that crashed gave no result and may be repeated; attempts are counted
    dc = _read(dec)
    _json(d / "cpc_test.json", {**cpc_test.run(cfg, rules, dc["measures"], dc["exploratory"]),
                                "attempt_number": f"attempt {state['attempts']}"})  # fmt: skip
    _json(lock, {**state, "completed": True})
    export(cfg)
    return 0


def status(config: str) -> int:
    cfg = _load(config)
    paths = Paths.from_config(cfg)
    n = len(load_patient_ids(cfg, "all")) if paths.patients_table.exists() else 0
    print(f"Stage 0: {'done, ' + str(n) + ' patients to analyse' if n else 'not done'}")
    for s in PER_PATIENT:
        print(f"Stage {s}: {count_done(cfg, s)} of {n} patients")
    print(f"recording length locked: {cfg.decisions.is_locked('analysis_minutes')}")
    d = paths.results / "study"
    print(f"decision made: {(d / 'decision.json').exists()}; CPC test done: {(d / 'cpc_test.json').exists()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eegtda.study", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--config", default="configs/viking.yaml")
    ap.add_argument("--jobs", type=int, default=1, help="patients at the same time (about 2 GB of memory each)")
    ap.add_argument("--cpc", action="store_true", help="the CPC test, after the outcome-blind part; runs once")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--new-version", action="store_true",
                    help="continue an output folder after an intended change of the code, before the CPC test")
    ap.add_argument("--export", action="store_true", help="only write results/export/study/ again")
    a = ap.parse_args(argv)
    try:
        if a.export:
            export(_load(a.config))
            return 0
        return status(a.config) if a.status else cpc_part(a.config) if a.cpc else blind_part(a.config, a.jobs, a.new_version)
    except ExportRefused as e:
        print(f"STOP: the export was refused ({e}). Nothing was written to the export folder.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
