"""Stages 4 and 5 entry points (global, outcome-blind)."""

from __future__ import annotations

from eegtda.cohort.split import load_patient_ids
from eegtda.config import Config
from eegtda.pilot import decision_rules, metric_check, reliability


def run_reliability(cfg: Config, patient_id: str | None = None) -> None:
    ids = load_patient_ids(cfg, "pilot")
    table = reliability.run_pilot_grid(cfg, ids)
    decision_rules.propose_decisions(cfg, table)  # writes proposals to results/pilot/; does NOT lock


def run_metric_check(cfg: Config, patient_id: str | None = None) -> None:
    metric_check.decide_pca(cfg, load_patient_ids(cfg, "pilot"))
