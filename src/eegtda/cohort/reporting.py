"""Stage 0 deliverables: flow diagram counts and CPC distribution tables."""

from __future__ import annotations

import pandas as pd

from eegtda.cohort.metadata import load_outcomes
from eegtda.config import Config
from eegtda.paths import Paths


def flow_table(cfg: Config) -> pd.DataFrame:
    """Counts at each inclusion/exclusion step (all patients -> has CPC -> EEG complete -> in the
    epoch -> coverage rule), by CPC. Needs the epoch definition (see docs/dataset.md)."""
    raise NotImplementedError("Stage 0: blocked on the days_from_arrest -> epoch definition")


def cpc_distribution(cfg: Config) -> pd.DataFrame:
    """Patients per CPC category (1-5, plus missing), overall and by discovery/confirmation subset.
    Counts only. Written to results/cohort_cpc_distribution.csv."""
    paths = Paths.from_config(cfg)
    outcomes = load_outcomes(cfg).copy()
    outcomes["cpc"] = outcomes["cpc"].map(lambda v: "missing" if pd.isna(v) else str(int(v)))
    if paths.split_table.exists():
        outcomes = outcomes.merge(pd.read_parquet(paths.split_table), on="patient_id", how="left")
    else:
        outcomes["subset"] = "all"
    table = outcomes.groupby(["cpc", "subset"]).size().unstack("subset", fill_value=0)
    table["total"] = table.sum(axis=1)
    paths.results.mkdir(parents=True, exist_ok=True)
    table.to_csv(paths.results / "cohort_cpc_distribution.csv")
    return table
