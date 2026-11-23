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
        locked = set(pd.read_parquet(paths.split_table)["patient_id"])
        current = set(metadata.load_patients(cfg)["patient_id"])
        if locked != current:
            raise RuntimeError(
                f"Patient set changed since the split was locked ({len(locked ^ current)} differences). "
                "Investigate before continuing; the split is never silently regenerated."
            )
        log.info("Split already locked; leaving it unchanged")
    else:
        split.make_split(cfg)
    if not paths.pilot_table.exists():
        split.select_pilot_ids(cfg)
    reporting.cpc_distribution(cfg)
    # TODO reporting.flow_table(cfg) once the days_from_arrest -> epoch definition is settled
