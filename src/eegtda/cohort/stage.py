"""Stage 0: read the metadata, choose files and patients, count who is left out. Reads CPC for the
flow table only."""

from __future__ import annotations

from eegtda.cohort import metadata, reporting
from eegtda.config import Config


def run(cfg: Config, patient_id: str | None = None) -> None:
    metadata.build_patient_tables(cfg)
    reporting.flow_table(cfg)
