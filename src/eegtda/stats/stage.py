"""Stage 11 entry points (global, outcome-linked)."""

from __future__ import annotations

from eegtda.cohort.split import Subset, load_patient_ids
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.stats.confirmation import ConfirmationGuard, config_fingerprint


def _locked_analysis(cfg: Config, subset: Subset) -> None:
    ids = load_patient_ids(cfg, subset)
    # 1. join covariates + outcomes (cohort.metadata) + benchmarks + topology + temporal tables
    # 2. y = outcome.encode_outcome(cpc, decisions['outcome_coding'])
    # 3. primary.joint_landscape_test (+ separate H0 / H1); primary.ordinal_landscape_model
    # 4. incremental.incremental_value (benchmarks-only vs benchmarks + landscape PCs)
    # 5. secondary.temporal_endpoint_test
    # 6. sensitivity.run_sensitivities(cfg, subset)
    # 7. Holm across the primary family; effect sizes + CIs; sign consistency across sites
    raise NotImplementedError(f"Stage 11 on {len(ids)} {subset} patients")


def run_discovery(cfg: Config, patient_id: str | None = None) -> None:
    """Fix every remaining choice (weighting, quantile, summary scalar, covariates) on DISCOVERY
    data, then lock them with `eegtda decisions lock`."""
    _locked_analysis(cfg, "discovery")


def run_confirmation(cfg: Config) -> None:
    """Run the locked analysis once on the confirmation subset."""
    guard = ConfirmationGuard(Paths.from_config(cfg).confirmation_lock)
    guard.acquire(cfg.decisions, config_fingerprint(cfg))
    _locked_analysis(cfg, "confirmation")
    guard.mark_completed()
