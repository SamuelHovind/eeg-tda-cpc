"""Stage registry and orchestrator.

Every stage is a module `eegtda.<pkg>.stage` exposing `run(cfg, patient_id=None)` (or another
`entry`). Per-patient stages are fanned out over patients; global stages run once.
Stages flagged `outcome_blind` execute inside the outcome guard.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass

from eegtda.cohort.split import Subset
from eegtda.config import Config
from eegtda.utils.logging import get_logger
from eegtda.utils.outcome_guard import outcome_blind

log = get_logger("pipeline")


@dataclass(frozen=True)
class Stage:
    id: int
    name: str
    phase: str  # phase0_pilot | phase1_discovery | phase3_interpretation (phase2 = `confirm`)
    module: str
    summary: str
    entry: str = "run"
    per_patient: bool = False
    outcome_blind: bool = True
    requires: tuple[str, ...] = ()  # decisions that must be locked (or proposed, for pilots)


STAGES: tuple[Stage, ...] = (
    Stage(
        0,
        "cohort_audit_split",
        "phase0_pilot",
        "eegtda.cohort.stage",
        "Inclusion, metadata, coverage map by CPC/site, discovery/confirmation split.",
        outcome_blind=False,
    ),
    Stage(
        1,
        "harmonize",
        "phase0_pilot",
        "eegtda.preprocessing.stage",
        "Channel map, unit scale, anti-aliased resample, band-pass + notch. No re-reference (Stages 2-3).",
        per_patient=True,
    ),
    Stage(
        2,
        "windows_qc_background",
        "phase0_pilot",
        "eegtda.windows.stage",
        "v2: non-overlapping windows at two scales, per-band sub-epoch QC, ACNS-style background.",
        per_patient=True,
        requires=(
            "window_length_s",
            "variability_window_s",
            "reference",
            "band",
            "sub_epoch_design",
            "clean_subepoch_fraction",
        ),
    ),
    Stage(
        3,
        "connectivity",
        "phase0_pilot",
        "eegtda.connectivity.stage",
        "v2: dwPLI^2 edge vectors per band and window from the clean sub-epochs, split halves,"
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
        "reliability_pilot",
        "phase0_pilot",
        "eegtda.pilot.stage",
        "Outcome-blind split-half reliability; proposes window length, band, suppressed-window rule.",
        entry="run_reliability",
    ),
    Stage(
        5,
        "metric_projection_check",
        "phase0_pilot",
        "eegtda.pilot.stage",
        "Euclidean on full edge vectors vs patient-weighted PCA; keep PCA only if it preserves distances.",
        entry="run_metric_check",
        requires=("window_length_s", "band", "sub_epoch_design"),
    ),
    Stage(
        6,
        "sample_clouds",
        "phase1_discovery",
        "eegtda.sampling.stage",
        "Equal windows per patient from clock-time bins; repeated subsamples; coverage rule.",
        per_patient=True,
        requires=(
            "suppressed_windows_in_primary_cloud",
            "sampling_bins",
            "cloud_size",
            "n_subsamples",
            "min_coverage_rule",
        ),
    ),
    Stage(
        7,
        "graph_topology",
        "phase1_discovery",
        "eegtda.topology.stage",
        "Pipeline v2: within-window flag-complex topology of the 19-electrode dwPLI graph (rank +"
        " absolute filtration), null-relative curves, split-half noise, patient means.",
        per_patient=True,
        requires=(
            "band",
            "landscape_grid",
            "landscape_n_levels",
            "analysis_minutes",
            "window_length_s",
            "persistent_laplacian_pairs",
            "edge_ranking",
        ),
    ),
    Stage(
        8,
        "window_variability",
        "phase1_discovery",
        "eegtda.temporal.stage",
        "v2: noise-corrected window-to-window SD of the excess H1 area and of path length.",
        per_patient=True,
        requires=(
            "band",
            "variability_window_s",
            "analysis_minutes",
            "landscape_grid",
            "landscape_n_levels",
            "edge_ranking",
        ),
    ),
    Stage(
        9,
        "patient_benchmarks",
        "phase1_discovery",
        "eegtda.benchmarks.stage",
        "v2: nuisance covariates and classical benchmarks on the windows Stage 7 used.",
        per_patient=True,
        requires=("band",),
    ),
    Stage(
        10,
        "pipeline_validation",
        "phase0_pilot",
        "eegtda.validation.stage",
        "Spectrum-preserving surrogates + simulated state switching; Gaussian null as sensitivity only.",
    ),
    Stage(
        11,
        "statistics",
        "phase1_discovery",
        "eegtda.stats.stage",
        "Group comparison of landscapes/Betti curves, joint H0+H1 test, incremental value, held-out "
        "classification benchmark, secondary temporal, sensitivities.",
        entry="run_discovery",
        outcome_blind=False,
        requires=("outcome_coding", "covariate_set", "h0_h1_weighting", "landscape_n_components"),
    ),
    Stage(
        12,
        "interpretation",
        "phase3_interpretation",
        "eegtda.interpretation.stage",
        "Quantitative description of the windows/patients driving differences; outcome-blind Mapper atlas.",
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
) -> None:
    stage = get_stage(stage_id)
    cfg.decisions.assert_available(stage.requires)
    log.info("Stage %d (%s)", stage.id, stage.name)

    if not stage.per_patient or patient_id is not None:
        _run_one(stage, cfg, patient_id)
        return

    from joblib import Parallel, delayed

    from eegtda.cohort.split import load_patient_ids

    ids = load_patient_ids(cfg, subset)
    log.info(
        "Running stage %d on %d patients (subset=%s, jobs=%d)", stage.id, len(ids), subset, n_jobs
    )
    Parallel(n_jobs=n_jobs)(delayed(_run_one)(stage, cfg, pid) for pid in ids)
