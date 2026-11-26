"""Stage 9 entry point (per patient), pipeline v2, and the cohort collection step.

`run` writes `Paths.patient_benchmarks(pid)` (one row), or `<file>.excluded.json` for a patient
Stage 7 excluded. `collect` concatenates every patient's row into `Paths.benchmarks_table`, the
cohort table Stage 11 reads.
"""

from __future__ import annotations

import json

import pandas as pd

from eegtda.benchmarks.patient_level import build_patient_benchmarks
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.utils.logging import get_logger

log = get_logger("benchmarks.stage")


def run(cfg: Config, patient_id: str | None = None) -> None:
    assert patient_id is not None, "per-patient stage"
    out = Paths.from_config(cfg).patient_benchmarks(patient_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    marker = out.with_suffix(".excluded.json")
    res = build_patient_benchmarks(cfg, patient_id)
    if isinstance(res, dict):
        out.unlink(missing_ok=True)
        marker.write_text(json.dumps(res["excluded"]), encoding="utf-8")
        log.info("Stage 9 %s: excluded by Stage 7 (%s)", patient_id, res["excluded"])
        return
    marker.unlink(missing_ok=True)
    res.to_parquet(out, index=False)
    log.info("Stage 9 %s: %d column(s) -> %s", patient_id, res.shape[1] - 1, out)


def collect(cfg: Config) -> pd.DataFrame:
    """Cohort benchmark table from the per-patient rows (patients without a row are left out)."""
    paths = Paths.from_config(cfg)
    files = sorted(paths.patient_benchmarks("_").parent.glob("*.parquet"))
    if not files:
        raise FileNotFoundError("no Stage 9 patient rows to collect; run Stage 9 first")
    table = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if table["patient_id"].duplicated().any():
        raise ValueError("duplicate patient_id in Stage 9 rows")
    table = table.sort_values("patient_id").reset_index(drop=True)
    paths.benchmarks_table.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(paths.benchmarks_table, index=False)
    log.info(
        "Stage 9 collect: %d patient(s), %d column(s) -> %s",
        len(table),
        table.shape[1] - 1,
        paths.benchmarks_table,
    )
    return table
