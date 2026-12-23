"""Stage registry and orchestrator.

Every stage is a module `eegtda.<pkg>.stage` exposing `run(cfg, patient_id=None)` (or another
`entry`). Per-patient stages are fanned out over patients; global stages run once.
Stages flagged `outcome_blind` execute inside the outcome guard.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from eegtda.cohort.split import Subset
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
    phase: str  # A_secure_blind | B_outside | C_secure_outcome (see PHASES)
    module: str
    summary: str
    entry: str = "run"
    per_patient: bool = False
    outcome_blind: bool = True
    requires: tuple[str, ...] = ()  # decisions that must be locked (or proposed, for pilots)


# Stages are numbered in the order they run (renumbered 2026-11-26; docs/pipeline_v2.md has the
# mapping from the old numbers). A: secure side, before the lock (Stage 0 reads outcomes only to
# count exclusions and stratify the split). B: outside, on exported aggregates and simulations.
# C: secure side, after every decision is locked.
PHASES = {
    "A_secure_blind": "secure side, outcome-blind, before the lock",
    "B_outside": "your machine: simulations and the lock",
    "C_secure_outcome": "secure side, outcome-linked, after the lock",
}

STAGES: tuple[Stage, ...] = (
    Stage(
        0,
        "cohort",
        "A_secure_blind",
        "eegtda.cohort.stage",
        "Analysis set (days 1-2, 19 channels, duplicate copies), CPC-stratified split, pilot,"
        " exclusion flow by CPC group (counts only).",
        outcome_blind=False,
    ),
    Stage(
        1,
        "harmonize",
        "A_secure_blind",
        "eegtda.preprocessing.stage",
        "Channel map, unit scale, anti-aliased resample to 128 Hz, band-pass + notch. No"
        " re-reference (Stages 2-3).",
        per_patient=True,
    ),
    Stage(
        2,
        "windows_qc_background",
        "A_secure_blind",
        "eegtda.windows.stage",
        "Non-overlapping windows at two scales, per-band sub-epoch QC, ACNS-style background.",
        per_patient=True,
        requires=(
            "window_length_s",
            "variability_window_s",
            "reference",
            "band",
            "sub_epoch_design",
            "clean_subepoch_fraction",
            "background_channel_rule",
        ),
    ),
    Stage(
        3,
        "connectivity",
        "A_secure_blind",
        "eegtda.connectivity.stage",
        "dwPLI^2 edge vectors per band and window from the clean sub-epochs, split halves,"
        " surrogate null, window benchmarks.",
        per_patient=True,
        requires=(
            "reference",
            "band",
            "sub_epoch_design",
            "clean_subepoch_fraction",
            "subepoch_count_rule",
        ),
    ),
    Stage(
        4,
        "graph_topology",
        "A_secure_blind",
        "eegtda.topology.stage",
        "Within-window flag-complex topology of the 19-electrode dwPLI^2 graph (rank + absolute"
        " filtration, both edge rankings), null-relative curves, split-half noise, patient means.",
        per_patient=True,
        requires=(
            "band",
            "landscape_grid",
            "landscape_n_levels",
            "analysis_minutes",
            "window_length_s",
            "persistent_laplacian_pairs",
            "edge_ranking",
            "residual_terms",
        ),
    ),
    Stage(
        5,
        "window_variability",
        "A_secure_blind",
        "eegtda.temporal.stage",
        "Noise-corrected window-to-window SD of the excess H1 area and of log path length.",
        per_patient=True,
        requires=(
            "band",
            "variability_window_s",
            "analysis_minutes",
            "landscape_grid",
            "landscape_n_levels",
            "edge_ranking",
            "residual_terms",
        ),
    ),
    Stage(
        6,
        "patient_benchmarks",
        "A_secure_blind",
        "eegtda.benchmarks.stage",
        "Nuisance covariates and classical benchmarks on the windows Stage 4 used.",
        per_patient=True,
        requires=("band",),
    ),
    Stage(
        7,
        "pilot_diagnostics",
        "A_secure_blind",
        "eegtda.pilot.stage",
        "Outcome-blind pilot diagnostics on the pilot patients (aggregates only), then the"
        " pre-registered rules (configs/pilot_rules.yaml) propose locks; nothing is locked.",
        entry="run_diagnostics",
    ),
    Stage(
        8,
        "validation",
        "B_outside",
        "eegtda.validation.stage",
        "Simulated cohorts matched to the masked pilot export run through the real Stage 9 code:"
        " error rates, power, residual confounding, pre-registered setting rules. Outside only.",
    ),
    Stage(
        9,
        "statistics",
        "C_secure_outcome",
        "eegtda.stats.stage",
        "Trend of the chosen readout across CPC 1-2 / 3 / 4-5, its incremental value over"
        " classical measures and clique counts, sensitivities, plot data; then one confirmation.",
        entry="run_discovery",
        outcome_blind=False,
        requires=("outcome_coding", "covariate_set", "analysis_population", "comparator_reduction",
                  "aim2_mode", "edge_ranking", "residual_terms", "topology_null",
                  "topology_aggregation", "primary_readout", "landscape_grid"),  # fmt: skip
    ),
    Stage(
        10,
        "interpretation",
        "C_secure_outcome",
        "eegtda.interpretation.stage",
        "Quantitative description of the windows/patients driving differences (Mapper deferred).",
        outcome_blind=False,
    ),
)


def get_stage(stage_id: int) -> Stage:
    for s in STAGES:
        if s.id == stage_id:
            return s
    raise KeyError(f"No such stage: {stage_id}")


def resolve(stage: Stage) -> Callable[..., None]:
    return getattr(importlib.import_module(stage.module), stage.entry)


def _run_one(stage: Stage, cfg: Config, patient_id: str | None) -> None:
    fn = resolve(stage)
    with outcome_blind() if stage.outcome_blind else nullcontext():
        fn(cfg, patient_id=patient_id)


def run_stage(
    stage_id: int,
    cfg: Config,
    patient_id: str | None = None,
    subset: Subset = "all",  # all | pilot | discovery | confirmation
    n_jobs: int = 1,
    resume: bool = False,  # skip patients finished earlier (results/progress/stage{N}/), mark new ones
) -> None:
    stage = get_stage(stage_id)
    if stage.id >= 5 and not cfg.topology.legacy_candidates:
        raise RuntimeError(f"Stage {stage.id} belongs to the old candidates (topology.legacy_candidates is false) "
                           "and does not see the study's measures; use `python -m eegtda.study`")  # fmt: skip
    cfg.decisions.assert_available(stage.requires)
    log.info("Stage %d (%s)", stage.id, stage.name)

    if not stage.per_patient or patient_id is not None:
        _run_one(stage, cfg, patient_id)
        return

    from joblib import Parallel, delayed

    from eegtda.cohort.split import load_patient_ids

    ids = load_patient_ids(cfg, subset)
    n_listed = len(ids)
    if resume:
        ids = [i for i in ids if not _marker(cfg, stage.id, i).exists()]
        if not ids:
            log.info("Stage %d: all %d patients were done before", stage.id, n_listed)
            return
    log.info(
        "Running stage %d on %d patients (subset=%s, jobs=%d)", stage.id, len(ids), subset, n_jobs
    )
    work = (delayed(_safe_one)(stage, cfg, pid, resume) for pid in ids)
    if not resume:
        res = Parallel(n_jobs=n_jobs)(work)
    else:
        failed = _marker(cfg, stage.id, "x", failed=True).parent
        for f in failed.iterdir() if failed.exists() else ():
            f.unlink()  # patients that failed earlier are tried again
        with Progress(f"Stage {stage.id} {LABELS.get(stage.id, stage.name)}", n_listed,
                      lambda: count_done(cfg, stage.id) + count_done(cfg, stage.id, failed=True)):  # fmt: skip
            res = Parallel(n_jobs=n_jobs)(work)
    report_failures(cfg, stage, [r for r in res if r is not None], n_listed)


LABELS = {1: "cleaning", 2: "usable minutes", 3: "networks", 4: "loops"}  # for the progress bar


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


def _safe_one(stage: Stage, cfg: Config, patient_id: str, mark: bool = False) -> tuple[str, str, str] | None:
    """One patient; a failure is caught and returned (id, error type, message) so that one bad
    recording does not stop the run (2026-12-21). With `mark` (study.py) the per-patient log lines,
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
