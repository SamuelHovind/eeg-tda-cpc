from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from eegtda.config import Config

REPO = Path(__file__).resolve().parents[1]

EEG_OLD = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
EEG_MODERN = ["O2", "O1", "P8", "P4", "Pz", "P3", "P7", "T8", "C4", "Cz", "C3", "T7", "F8", "F4", "Fz", "F3", "F7", "Fp2", "Fp1"]
EXTRAS = ["EKG", "EMG1", "EMG2", "EMG3", "A1", "A2", "MK"]

# 40 patients: CPC counts 10/8/6/8/6 plus two without a CPC
CPCS: list[int | None] = [1] * 10 + [2] * 8 + [3] * 6 + [4] * 8 + [5] * 6 + [None] * 2


@pytest.fixture
def tmp_configs(tmp_path: Path) -> Path:
    """A private copy of configs/ so tests can lock decisions without touching the repo."""
    dst = tmp_path / "configs"
    shutil.copytree(REPO / "configs", dst)
    return dst


@pytest.fixture
def fast_topology(monkeypatch):
    """Small Stage 4/5 nulls (random orders, shuffles, static-surrogate draws) so tests stay fast.
    Stage 5 reaches the null through stage4.decision_null, so patching Stage 4 covers both."""
    import numpy as np

    from eegtda.topology import candidates
    from eegtda.topology import graph_topology as gt
    from eegtda.topology import stage as stage4

    def small_null(n, grid, n_levels, n_orders, seed, ranking="raw", distance=False):
        return gt.rank_null(
            n, np.array(grid), n_levels, n_orders=60, seed=1, ranking=ranking, distance=distance
        )

    def small_fixed(n, grid, n_levels, n_orders, seed):
        return candidates.fixed_nulls(n, np.array(grid), n_levels, 60, 1)

    real = stage4.patient_candidates

    def small_candidates(*args, **kwargs):
        args = list(args)
        if len(args) > 5:
            args[5] = min(int(args[5]), 15)  # n_perm
        kwargs["n_static_draws"] = 20
        return real(*args, **kwargs)

    monkeypatch.setattr(stage4, "_null", small_null)
    monkeypatch.setattr(stage4, "_fixed_nulls", small_fixed)
    monkeypatch.setattr(stage4, "patient_candidates", small_candidates)


@pytest.fixture
def cfg(tmp_configs: Path) -> Config:
    return Config.load(tmp_configs / "default.yaml")


@pytest.fixture
def cfg_pilot(tmp_configs: Path) -> Config:
    return Config.load(tmp_configs / "default.yaml", allow_proposed=True)


def _channels(labels: list[str], fs: float, unit: str, seconds: float) -> list[dict]:
    return [
        {
            "label": lab,
            "physical_dimension": unit,
            "physical_min": -3200,
            "physical_max": 3200,
            "digital_min": -32768,
            "digital_max": 32767,
            "sample_count": int(fs * seconds),
            "samples_per_data_record": int(fs),
            "sampling_rate_hz": fs,
        }
        for lab in labels
    ]


def make_dataset(root: Path) -> Path:
    """Synthetic stand-in for the private dataset: metadata.csv (with the real column names, incl.
    the 'adf_' spelling), JSON sidecars and empty .edf files. Layout A: old names, uV, 256 Hz.
    Layout B: modern names in another order, mV, 200 Hz."""
    (root / "edf").mkdir(parents=True)
    (root / "json").mkdir()
    rows = []
    for i, cpc in enumerate(CPCS):
        pid = f"P{i:03d}"
        for s in range(1 + i % 3):
            rec = f"{pid}-R{s}"
            seconds = 3600 * (1 + s)
            if i % 2 == 0:
                ch = _channels(EEG_OLD + EXTRAS, 256.0, "uV", seconds)
            else:
                ch = _channels(EEG_MODERN + EXTRAS[:2], 200.0, "mV", seconds)
            (root / "json" / f"{rec}.json").write_text(json.dumps({"channels": ch}))
            (root / "edf" / f"{rec}.edf").write_bytes(b"")
            last = i == len(CPCS) - 1 and s == i % 3
            cpc_text = "" if cpc is None else (f"CPC {cpc}" if i % 7 == 0 else str(cpc))
            rows.append(
                {
                    "edf_file": f"{rec}.edf" if last else f"edf/{rec}.edf",  # last one: resolved by name
                    "json_file": f"json/{rec}.json",
                    "recording_key": rec,
                    "patient_key": pid,
                    "edf_sequence": s,
                    "sex": "M" if i % 2 else "F",
                    "cpc_discharge": cpc_text,
                    "days_from_arrest": s + 1,  # days 1-3: day 3 files are outside the analysis days
                    "adf_duration_seconds": seconds,
                    "recording_duration_seconds": seconds + 30,
                }
            )
    csv = root / "metadata.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return csv


@pytest.fixture
def dcfg(cfg: Config, tmp_path: Path) -> Config:
    """Config pointing at a synthetic dataset, with a small pilot."""
    csv = make_dataset(tmp_path / "dataset")
    return dataclasses.replace(
        cfg,
        dataset=dataclasses.replace(cfg.dataset, metadata_csv=str(csv)),
        cohort=dataclasses.replace(cfg.cohort, pilot=dataclasses.replace(cfg.cohort.pilot, n_patients=10)),
    )
