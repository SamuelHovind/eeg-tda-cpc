"""The five stages and how they are run: Stage 0 once, Stages 1-4 per patient, in parallel and safe to
stop and restart. Stages 1-4 run inside the outcome guard: they cannot read CPC."""

from __future__ import annotations

import importlib
import logging
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from eegtda.config import Config
from eegtda.paths import Paths, file_id
from eegtda.utils.logging import get_logger
from eegtda.utils.outcome_guard import outcome_blind
from eegtda.utils.progress import Progress

log = get_logger("pipeline")


@dataclass(frozen=True)
class Stage:
    id: int
    name: str
    module: str
    per_patient: bool = True
    outcome_blind: bool = True


STAGES: tuple[Stage, ...] = (
    Stage(0, "cohort", "eegtda.cohort.stage", per_patient=False, outcome_blind=False),
    Stage(1, "cleaning", "eegtda.preprocessing.stage"),
    Stage(2, "usable minutes", "eegtda.windows.stage"),
    Stage(3, "networks", "eegtda.connectivity.stage"),
    Stage(4, "loops", "eegtda.topology.stage"),
)


def get_stage(stage_id: int) -> Stage:
    return next(s for s in STAGES if s.id == stage_id)


def _run_one(stage: Stage, cfg: Config, patient_id: str | None) -> None:
    fn = importlib.import_module(stage.module).run
    with outcome_blind() if stage.outcome_blind else nullcontext():
        fn(cfg, patient_id=patient_id)


def run_stage(stage_id: int, cfg: Config, n_jobs: int = 1, resume: bool = False) -> None:
    """Stage 0 once; Stages 1-4 for every eligible patient. `resume`: skip patients finished earlier
    (results/progress/stage{N}/) and mark new ones."""
    stage = get_stage(stage_id)
    log.info("Stage %d (%s)", stage.id, stage.name)
    if not stage.per_patient:
        _run_one(stage, cfg, None)
        return

    from joblib import Parallel, delayed

    from eegtda.cohort.metadata import eligible_ids

    ids = eligible_ids(cfg)
    n_listed = len(ids)
    if resume:
        ids = [i for i in ids if not _marker(cfg, stage.id, i).exists()]
        if not ids:
            log.info("Stage %d: all %d patients were done before", stage.id, n_listed)
            return
    log.info("Running stage %d on %d patients (jobs=%d)", stage.id, len(ids), n_jobs)
    work = (delayed(_safe_one)(stage, cfg, pid, resume) for pid in ids)
    failed = _marker(cfg, stage.id, "x", failed=True).parent
    for f in failed.iterdir() if failed.exists() else ():
        f.unlink()  # patients that failed earlier are tried again
    with Progress(f"Stage {stage.id} {stage.name}", n_listed,
                  lambda: count_done(cfg, stage.id) + count_done(cfg, stage.id, failed=True)):  # fmt: skip
        res = Parallel(n_jobs=n_jobs)(work)
    report_failures(cfg, stage, [r for r in res if r is not None], n_listed)


def _marker(cfg: Config, stage_id: int, patient_id: str, failed: bool = False) -> Path:
    name = f"stage{stage_id}" + ("_failed" if failed else "")
    return Paths.from_config(cfg).results / "progress" / name / file_id(patient_id)


def _mark(cfg: Config, stage_id: int, patient_id: str, failed: bool = False) -> None:
    f = _marker(cfg, stage_id, patient_id, failed)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.touch()


def count_done(cfg: Config, stage_id: int, failed: bool = False) -> int:
    d = _marker(cfg, stage_id, "x", failed).parent
    return sum(1 for _ in d.iterdir()) if d.exists() else 0


def failed_ids(cfg: Config) -> set[str]:
    """Marks of the patients that a program error stopped in any stage."""
    dirs = [_marker(cfg, s.id, "x", failed=True).parent for s in STAGES if s.per_patient]
    return {f.name for d in dirs if d.exists() for f in d.iterdir()}


def unfinished(cfg: Config) -> int:
    """Patients who are neither through every stage nor stopped by a program error."""
    from eegtda.cohort.metadata import eligible_ids

    per = [s.id for s in STAGES if s.per_patient]
    bad = failed_ids(cfg)
    return sum(file_id(i) not in bad and not all(_marker(cfg, s, i).exists() for s in per) for i in eligible_ids(cfg))


def _safe_one(stage: Stage, cfg: Config, patient_id: str, mark: bool = False) -> tuple[str, str, str] | None:
    """One patient; a failure is caught and returned (id, error type, message) so that one bad
    recording does not stop the run. With `mark` (study.py) the per-patient log lines,
    which name patients, are off and a finished patient is marked."""
    root = logging.getLogger("eegtda")
    level = root.level
    try:
        if mark:
            root.setLevel(logging.WARNING)
        _run_one(stage, cfg, patient_id)
        if mark:
            _mark(cfg, stage.id, patient_id)
        return None
    except Exception as e:  # noqa: BLE001 - every failure is reported by type below
        if mark:
            _mark(cfg, stage.id, patient_id, failed=True)  # so that the progress bar counts it
        return patient_id, type(e).__name__, str(e)[:500]
    finally:
        root.setLevel(level)


def report_failures(cfg: Config, stage: Stage, fails: list[tuple[str, str, str]], n: int) -> None:
    """Write results/failures/stage{N}.json (patient ids and messages: stays on the secure side)
    and log only counts by error type. Raises if every patient failed."""
    import json
    from collections import Counter

    out = Paths.from_config(cfg).results / "failures"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"stage{stage.id}.json"
    f.write_text(json.dumps([{"patient_id": p, "error": t, "message": m} for p, t, m in fails],
                            indent=1), encoding="utf-8")  # fmt: skip
    if not fails:
        log.info("Stage %d: all %d patients done", stage.id, n)
        return
    by_type = Counter(t for _, t, _ in fails)
    log.warning("Stage %d: %d of %d patients failed (%s); details in %s", stage.id, len(fails), n,
                ", ".join(f"{t}: {c}" for t, c in by_type.most_common()), f)  # fmt: skip
    if len(fails) == n:
        raise RuntimeError(f"Stage {stage.id}: every patient failed; first error: {fails[0][1]}: {fails[0][2]}")
