"""Stage 7: outcome-blind pilot diagnostics (global, pilot patients, aggregates only).

Runs every pilot test on the pilot subset and writes one JSON per test plus pilot_report.json
(all of them) to results/pilot/. Nothing here reads outcomes (outcome_blind guard), and nothing is
locked: if configs/pilot_rules.yaml exists, pilot/decide.py then turns the report into
proposed_locks.yaml and decide_trace.json; locking stays a separate, explicit
`eegtda decisions lock` step.

  electrode_strength   decision edge_ranking          pilot/electrode_strength.py
  background_rule      decision background_channel_rule  pilot/measurability.py
  signal_above_noise   tests 1-2                      pilot/measurability.py
  signal_vs_surrogates tests 1-2, chance reference    pilot/measurability.py
  geometry             test 4, decision residual_terms   pilot/measurability.py
  reliability          test 7                         pilot/reliability.py
  signal_quality       readouts vs edge-profile reliability and amplitude; decision
                       matching_reliability_target   pilot/reliability.py
  redundancy           tests 8/8b (classical, clique counts, regional)  pilot/redundancy.py
  loop_presence        test 9 (data side)             pilot/reliability.py
  null_calibration     test 10, decision topology_null   pilot/null_calibration.py
  planted_loops        test 11                        pilot/planted.py
  stage8_inputs        readout distributions and correlations for the Stage 8 simulator
                                                      pilot/stage8_inputs.py
  excess_curves        mean excess Betti-1 curve per candidate (descriptive, for the plots)
                                                      pilot/curves.py

Not built: modularity and reference curves (tests 5-6, descriptive). Runtime is dominated by the
calibration and the planted loops (about 8 s per patient each on the npz data).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from eegtda.cohort.split import load_patient_ids
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.pilot import electrode_strength
from eegtda.pilot.common import pilot_inputs
from eegtda.pilot.curves import excess_curves
from eegtda.pilot.measurability import (
    background_rule_check,
    geometry,
    primary_windows,
    signal_above_noise,
    signal_vs_surrogates,
)
from eegtda.pilot.null_calibration import calibration_report
from eegtda.pilot.planted import planted_report
from eegtda.pilot.redundancy import redundancy_report
from eegtda.pilot.reliability import candidate_reliability, loop_presence, signal_quality
from eegtda.pilot.stage8_inputs import stage8_inputs
from eegtda.utils.logging import get_logger
from eegtda.utils.outcome_guard import outcome_blind

log = get_logger("pilot.stage")


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None  # JSON has no NaN
    return x


N_SECTIONS = 14


def _timed(k: int, name: str, fn: Callable[[], Any]) -> Any:
    """Run one Stage 7 section with a start and a finish log line (progress without IDs)."""
    log.info("Stage 7 [%d/%d] %s ...", k, N_SECTIONS, name)
    t0 = time.monotonic()
    out = fn()
    log.info("Stage 7 [%d/%d] %s done in %.0f s", k, N_SECTIONS, name, time.monotonic() - t0)
    return out


def pilot_report(cfg: Config, patient_ids: list[str]) -> dict:
    rule = str(cfg.decisions.get("background_channel_rule"))
    log.info("Stage 7: %d pilot patients; the slow sections are null calibration and planted "
             "rings (per-patient progress is logged)", len(patient_ids))  # fmt: skip
    with outcome_blind():
        reports: dict = {
            "electrode_strength": _timed(1, "electrode strength", lambda: electrode_strength
                                         .electrode_strength_report(cfg, patient_ids))  # fmt: skip
        }
        tables = _timed(2, "reading window tables", lambda: primary_windows(cfg, patient_ids))
        reports["background_rule"] = background_rule_check(tables)
        reports["signal_above_noise"] = signal_above_noise(tables, rule)
        inputs = _timed(3, "reading Stage 3/4/6 outputs",
                        lambda: list(pilot_inputs(cfg, patient_ids, with_noise=True)))  # fmt: skip
        reports["signal_vs_surrogates"] = _timed(4, "signal vs surrogates",
                                                 lambda: signal_vs_surrogates(inputs))  # fmt: skip
        reports["geometry"] = _timed(5, "geometry", lambda: geometry(inputs))
        reports["reliability"] = _timed(6, "reliability", lambda: candidate_reliability(inputs))
        reports["signal_quality"] = _timed(7, "signal quality", lambda: signal_quality(
            inputs, float(cfg.stats.suppression_max)))  # fmt: skip
        reports["redundancy"] = _timed(8, "redundancy",
                                       lambda: redundancy_report(inputs, reports["reliability"]))  # fmt: skip
        reports["loop_presence"] = _timed(9, "loop presence", lambda: loop_presence(inputs))
        reports["null_calibration"] = _timed(10, "null calibration",
                                             lambda: calibration_report(cfg, inputs))  # fmt: skip
        reports["planted_loops"] = _timed(11, "planted rings", lambda: planted_report(cfg, inputs))
        reports["excess_curves"] = _timed(12, "excess curves", lambda: excess_curves(cfg, inputs))
        reports["stage8_inputs"] = _timed(13, "Stage 8 inputs", lambda: stage8_inputs(cfg, inputs))
    return {"n_pilot_patients": len(patient_ids), "n_with_topology": len(inputs), **reports}


def run_diagnostics(cfg: Config, patient_id: str | None = None) -> None:
    ids = load_patient_ids(cfg, "pilot")
    report = _plain(pilot_report(cfg, ids))
    out = Paths.from_config(cfg).pilot_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, part in report.items():
        if isinstance(part, dict):
            (out / f"{name}.json").write_text(
                json.dumps({"subset": "pilot", **part}, indent=1), encoding="utf-8"
            )
    (out / "pilot_report.json").write_text(
        json.dumps({"subset": "pilot", **report}, indent=1), encoding="utf-8"
    )
    rules = cfg.root / "configs" / "pilot_rules.yaml"
    if rules.exists():  # proposals only; locking stays `eegtda decisions lock`
        from eegtda.pilot import decide

        res = _timed(14, "decision rules", lambda: decide.run(cfg, rules))
        log.info("Stage 7 decision rules: %s (%s)", res["verdict"], res["reason"])
    cal = report["null_calibration"]["own_null_with_surrogates_as_data"]
    log.info(
        "Stage 7: %d pilot patients (%d with topology); own-null false-positive rate, noderes per window %s",
        report["n_pilot_patients"],
        report["n_with_topology"],
        (cal.get("noderes_win") or {}).get("false_positive_rate", {}).get("rate"),
    )
