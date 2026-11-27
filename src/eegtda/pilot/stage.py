"""Stage 7: outcome-blind pilot diagnostics (global, pilot patients, aggregates only).

So far: the electrode-strength gate for decision `edge_ranking` (pilot/electrode_strength.py).
The full set of pilot tests (signal above noise, geometry, modules, reliability, redundancy, loop
presence, false-positive rate on the surrogates, planted-loop sensitivity) and the pre-registered
decision rules are added here next; results go to results/pilot/, never to decisions.locked.yaml
(locking is a separate, explicit step).
"""

from __future__ import annotations

from eegtda.config import Config
from eegtda.pilot import electrode_strength
from eegtda.utils.logging import get_logger

log = get_logger("pilot.stage")


def run_diagnostics(cfg: Config, patient_id: str | None = None) -> None:
    report = electrode_strength.run(cfg, subset="pilot")
    log.info(
        "Stage 7 electrode-strength gate: %d patients, node_r2 median %.3f (chance %.3f)",
        report["n_patients"],
        report["node_r2"]["median"],
        report["node_r2_chance"],
    )
