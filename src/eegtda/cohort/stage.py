"""Stage 0 entry point: ingest, audit, split. Global, outcome-linked (tabulates coverage by CPC).

Idempotent: re-running refreshes the tables but never regenerates an existing split or pilot
sample; it checks that the patient set still matches the locked split.
"""

from __future__ import annotations

import pandas as pd

from eegtda.cohort import coverage, metadata, reporting, split
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.utils.logging import get_logger

log = get_logger("cohort.stage")


def run(cfg: Config, patient_id: str | None = None) -> None:
    paths = Paths.from_config(cfg)
    metadata.build_patient_tables(cfg)
    cov = coverage.raw_coverage(cfg)
    paths.results.mkdir(parents=True, exist_ok=True)
    by_cpc = coverage.coverage_by_outcome(cov, metadata.load_outcomes(cfg))
    by_cpc.to_csv(paths.results / "cohort_coverage_by_cpc_day.csv", index=False)

    if paths.split_table.exists():
        locked_split = pd.read_parquet(paths.split_table)
        locked = set(locked_split["patient_id"])
        patients = metadata.load_patients(cfg)
        current = set(patients["patient_id"])
        if locked != current:
            raise RuntimeError(
                f"Patient set changed since the split was locked ({len(locked ^ current)} differences). "
                "Investigate before continuing; the split is never silently regenerated."
            )
        was_ineligible = set(locked_split.loc[locked_split["subset"] == "ineligible", "patient_id"])
        now_ineligible = set(patients.loc[~patients["eligible"].astype(bool), "patient_id"])
        if was_ineligible != now_ineligible:
            raise RuntimeError(
                f"Eligibility changed since the split was locked ({len(was_ineligible ^ now_ineligible)} "
                "patient(s); a split made before the analysis-day rule has no 'ineligible' subset). "
                "If no outcome-linked analysis has used the split yet, delete split.parquet and "
                "pilot.parquet and rerun Stage 0; otherwise investigate."
            )
        log.info("Split already locked; leaving it unchanged")
    else:
        split.make_split(cfg)
    if not paths.pilot_table.exists():
        split.select_pilot_ids(cfg)
    reporting.cpc_distribution(cfg)
    reporting.flow_table(cfg)
