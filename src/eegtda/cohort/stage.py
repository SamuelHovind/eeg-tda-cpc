"""Stage 0: read the metadata, choose files and patients. CPC is copied to a table of its own, unused."""

from __future__ import annotations

from eegtda.cohort import metadata
from eegtda.config import Config


def run(cfg: Config, patient_id: str | None = None) -> None:
    metadata.build_patient_tables(cfg)
