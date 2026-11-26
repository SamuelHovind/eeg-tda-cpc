"""Discovery / confirmation split and pilot selection. Locked before any outcome-linked analysis.

metadata.csv has no site column, so a held-out-site split is not possible. The implemented
strategy is a patient-level random split stratified by CPC. The split is persisted and is never
silently regenerated.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from eegtda.cohort.metadata import index_recordings, load_outcomes, load_patients
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.utils.logging import get_logger
from eegtda.utils.outcome_guard import outcome_blind
from eegtda.utils.seeds import make_rng

log = get_logger("cohort.split")

Subset = Literal["all", "pilot", "discovery", "confirmation"]


def make_split(cfg: Config) -> pd.DataFrame:
    """Create and persist split.parquet (patient_id, subset).

    subset is 'ineligible' for patients without an analysed recording (Stage 0 analysis set:
    days 1-2, 19 channels), else 'discovery' | 'confirmation' for patients with a CPC and
    'no_outcome' otherwise. Stratified by CPC (1-5) among eligible patients, with
    cfg.cohort.split.discovery_fraction going to discovery (rounded up per stratum). Outcome-linked, so it runs in Stage 0 before any features exist.
    Refuses to overwrite an existing split: the split is part of the locked design.
    """
    paths = Paths.from_config(cfg)
    if paths.split_table.exists():
        raise FileExistsError("split.parquet already exists; the split is locked and is never regenerated.")
    strategy = cfg.cohort.split.strategy
    if strategy == "by_site":
        raise NotImplementedError("by_site split needs a site column; metadata.csv has none (see docs/dataset.md).")
    if strategy != "stratified_random":
        raise ValueError(f"Unknown split strategy {strategy!r}")

    outcomes = load_outcomes(cfg)
    eligible = set(load_patients(cfg).query("eligible")["patient_id"])
    rng = make_rng(cfg.project.seed, "split")
    subset = pd.Series("no_outcome", index=outcomes["patient_id"].to_numpy(), dtype="object")
    subset[~subset.index.isin(list(eligible))] = "ineligible"
    stratify = outcomes[outcomes["patient_id"].isin(list(eligible))].dropna(subset=["cpc"])
    for _cpc, ids in stratify.groupby("cpc")["patient_id"]:
        shuffled = sorted(ids)
        rng.shuffle(shuffled)
        n_disc = int(np.ceil(cfg.cohort.split.discovery_fraction * len(shuffled)))
        subset.loc[shuffled[:n_disc]] = "discovery"
        subset.loc[shuffled[n_disc:]] = "confirmation"

    split = subset.rename_axis("patient_id").rename("subset").reset_index().sort_values("patient_id")
    paths.cohort_dir.mkdir(parents=True, exist_ok=True)
    split.to_parquet(paths.split_table, index=False)
    log.info("Split written: %s", split["subset"].value_counts().to_dict())
    return split


def _proportional_sample(groups: dict[str, list[str]], n: int, rng: np.random.Generator) -> list[str]:
    """~n ids drawn proportionally to group size, at least one per group while room remains."""
    everyone = sorted(i for ids in groups.values() for i in ids)
    n = min(n, len(everyone))
    chosen: set[str] = set()
    for key in sorted(groups):
        ids = sorted(groups[key])
        rng.shuffle(ids)
        chosen.update(ids[: max(1, round(n * len(ids) / len(everyone)))])
    picked = sorted(chosen)
    if len(picked) > n:
        picked = sorted(str(x) for x in rng.choice(picked, size=n, replace=False))
    elif len(picked) < n:
        rest = sorted(set(everyone) - chosen)
        picked = sorted(picked + [str(x) for x in rng.choice(rest, size=n - len(picked), replace=False)])
    return picked


def select_pilot_ids(cfg: Config) -> list[str]:
    """Pilot sample (cfg.cohort.pilot.n_patients) drawn from DISCOVERY patients, outcome-blind:
    stratified by the channel-layout signature of the patient's first recording (a hardware proxy,
    since there is no site column). Persisted to pilot.parquet."""
    paths = Paths.from_config(cfg)
    if paths.pilot_table.exists():
        raise FileExistsError("pilot.parquet already exists; the pilot sample is fixed.")
    with outcome_blind():
        split = pd.read_parquet(paths.split_table)
        discovery = set(split.loc[split["subset"] == "discovery", "patient_id"])
        rec = index_recordings(cfg).sort_values(["patient_id", "file_order"])
        rec = rec[rec["analysed"]]
        first_layout = rec.groupby("patient_id")["layout_id"].first()
        groups: dict[str, list[str]] = {}
        for pid in sorted(discovery):
            groups.setdefault(str(first_layout.get(pid, "unknown")), []).append(pid)
        ids = _proportional_sample(groups, cfg.cohort.pilot.n_patients, make_rng(cfg.project.seed, "pilot"))
        pd.DataFrame({"patient_id": ids}).to_parquet(paths.pilot_table, index=False)
    log.info("Pilot sample: %d patients", len(ids))
    return ids


def load_patient_ids(cfg: Config, subset: Subset = "all") -> list[str]:
    paths = Paths.from_config(cfg)
    if subset == "all":  # every eligible patient (an analysed recording); never the ineligible ones
        patients = load_patients(cfg)
        return sorted(patients.loc[patients["eligible"].astype(bool), "patient_id"])
    if subset == "pilot":
        if not paths.pilot_table.exists():
            raise FileNotFoundError("pilot.parquet not found; run Stage 0 first.")
        return sorted(pd.read_parquet(paths.pilot_table)["patient_id"])
    if not paths.split_table.exists():
        raise FileNotFoundError("split.parquet not found; run Stage 0 first.")
    split = pd.read_parquet(paths.split_table)
    return sorted(split.loc[split["subset"] == subset, "patient_id"])
