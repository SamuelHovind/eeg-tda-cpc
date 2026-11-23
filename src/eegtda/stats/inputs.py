"""The patient-level analysis table consumed by Stage 11.

Contract with the upstream stages (one row per patient, patient = unit of inference):

  Stage 7  ``Paths.topology(pid)`` .npz with (n_levels, n_grid) arrays named
           ``{landscape|betti}_h{0|1}_{norm|raw}[_{variant}]`` (Betti curves have n_levels = 1).
           ``variant`` marks a sensitivity recomputation, e.g. ``cont`` (continuous background
           only), ``occ`` (occupancy-equalized), ``excess`` (real minus Gaussian-null mean),
           ``altwin`` / ``altband`` (the alternative window length / band).
  Stage 9  ``Paths.benchmarks_table``: patient_id + numeric benchmark columns (background time
           fractions, suppression, band power, mean dwPLI, spread, participation ratio, mean
           nearest-neighbour distance, raw H0 total persistence, reliability index, ...).
  Stage 8  ``Paths.temporal(pid)``: one row with ``recurrence_scalar`` (locked summary),
           ``leave_and_return`` (secondary) and ``autocorr_scalar`` (the comparator).
  Stage 0  patients table (covariates), recordings table (layout_id), outcomes table (CPC).

Nothing here reads outcomes except `load_stats_data`, which refuses to run outcome-blind.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from eegtda.cohort.metadata import index_recordings, load_outcomes, load_patients
from eegtda.cohort.split import Subset, load_patient_ids
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.topology.landscapes import make_grid
from eegtda.utils.outcome_guard import assert_outcome_access_allowed


def curve_key(kind: str, h: int, scale: str = "norm", variant: str = "") -> str:
    """Name of one curve block inside a topology file / StatsData.curves."""
    if kind not in ("landscape", "betti"):
        raise ValueError(f"kind must be 'landscape' or 'betti', got {kind!r}")
    return f"{kind}_h{h}_{scale}" + (f"_{variant}" if variant else "")


@dataclass
class StatsData:
    """Aligned patient-level tables. Row i of every member describes patient_ids[i]."""

    patient_ids: np.ndarray  # (n,) str
    cpc: np.ndarray  # (n,) int 1-5
    grid: np.ndarray  # (G,) scale-normalized filtration grid
    curves: dict[str, np.ndarray]  # key -> (n, L, G)
    benchmarks: pd.DataFrame  # (n, p) numeric, index = patient_ids
    covariates: pd.DataFrame  # (n, q) numeric (categoricals already dummy-coded)
    strata: np.ndarray  # (n,) permutation / CV strata labels
    layout: np.ndarray | None = None  # (n,) hardware proxy, for leave-one-layout-out
    temporal: pd.DataFrame | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.patient_ids)

    def select(self, mask: np.ndarray) -> StatsData:
        mask = np.asarray(mask, dtype=bool)
        return StatsData(
            patient_ids=self.patient_ids[mask],
            cpc=self.cpc[mask],
            grid=self.grid,
            curves={k: v[mask] for k, v in self.curves.items()},
            benchmarks=self.benchmarks.loc[mask],
            covariates=self.covariates.loc[mask],
            strata=self.strata[mask],
            layout=None if self.layout is None else self.layout[mask],
            temporal=None if self.temporal is None else self.temporal.loc[mask],
            meta=dict(self.meta),
        )

    def has_variant(self, kind: str = "landscape", scale: str = "norm", variant: str = "") -> bool:
        return all(curve_key(kind, h, scale, variant) in self.curves for h in (0, 1))

    def blocks(
        self, kind: str = "landscape", scale: str = "norm", variant: str = ""
    ) -> dict[str, np.ndarray]:
        """{'h0': (n, L*G), 'h1': (n, L*G)} flattened curves of one variant."""
        out = {}
        for h in (0, 1):
            key = curve_key(kind, h, scale, variant)
            if key not in self.curves:
                raise KeyError(f"Curves {key!r} are not available (upstream variant not computed)")
            arr = self.curves[key]
            out[f"h{h}"] = arr.reshape(arr.shape[0], -1)
        return out


def make_strata(columns: pd.DataFrame, min_size: int) -> np.ndarray:
    """One label per patient from the joint levels of `columns`; strata with fewer than
    `min_size` patients are pooled into 'pooled' so permutations stay informative."""
    if columns.shape[1] == 0:
        return np.zeros(len(columns), dtype=object)
    labels = columns.astype(str).agg("|".join, axis=1).to_numpy(dtype=object)
    counts = pd.Series(labels).value_counts()
    small = set(counts.index[counts < min_size])
    return np.array(["pooled" if lab in small else lab for lab in labels], dtype=object)


def _dummy_code(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.get_dummies(df, drop_first=True, dtype=float)
    return out.astype(float)


def load_stats_data(cfg: Config, subset: Subset) -> StatsData:
    """Assemble the analysis table for a subset (discovery | confirmation | all).

    Patients without a CPC or without a topology file are dropped and counted in ``meta``
    (never silently): ``n_requested``, ``n_without_cpc``, ``n_without_topology``.
    """
    assert_outcome_access_allowed("the Stage 11 analysis table")
    paths = Paths.from_config(cfg)
    ids = load_patient_ids(cfg, subset)
    outcomes = load_outcomes(cfg).set_index("patient_id")["cpc"]
    have_cpc = [i for i in ids if i in outcomes.index and pd.notna(outcomes[i])]
    have_topo = [i for i in have_cpc if paths.topology(i).exists()]
    meta: dict[str, Any] = {
        "n_requested": len(ids),
        "n_without_cpc": len(ids) - len(have_cpc),
        "n_without_topology": len(have_cpc) - len(have_topo),
    }
    if not have_topo:
        raise FileNotFoundError("No patient has both a CPC and a Stage 7 topology file")
    ids = have_topo

    curves: dict[str, list[np.ndarray]] = {}
    for pid in ids:
        with np.load(paths.topology(pid)) as npz:
            for key in npz.files:
                if key.startswith(("landscape_", "betti_")):
                    curves.setdefault(key, []).append(np.asarray(npz[key], dtype=float))
    stacked = {k: np.stack(v) for k, v in curves.items() if len(v) == len(ids)}
    meta["partial_variants"] = sorted(set(curves) - set(stacked))
    grid = make_grid(cfg.decisions.get("landscape_grid"))

    bench = pd.read_parquet(paths.benchmarks_table).set_index("patient_id").loc[ids]
    patients = load_patients(cfg).set_index("patient_id").loc[ids]
    cov_names = [c for c in cfg.decisions.get("covariate_set") if c in patients.columns]
    meta["covariates_missing"] = [c for c in cfg.decisions.get("covariate_set") if c not in patients.columns]
    covariates = _dummy_code(patients[cov_names]) if cov_names else pd.DataFrame(index=patients.index)

    rec = index_recordings(cfg).sort_values(["patient_id", "edf_sequence"])
    layout = rec.groupby("patient_id")["layout_id"].first().reindex(ids)
    strata_src = pd.DataFrame(index=pd.Index(ids))
    for col in cfg.stats.strata:
        if col == "layout_id":
            strata_src[col] = layout.to_numpy()
        elif col in patients.columns:
            strata_src[col] = patients[col].to_numpy()
    strata = make_strata(strata_src, cfg.stats.min_stratum_size)

    temporal = None
    frames = [pd.read_parquet(paths.temporal(i)).assign(patient_id=i) for i in ids if paths.temporal(i).exists()]
    if len(frames) == len(ids):
        temporal = pd.concat(frames).groupby("patient_id").first().loc[ids]

    return StatsData(
        patient_ids=np.array(ids, dtype=object),
        cpc=outcomes.loc[ids].to_numpy(dtype=int),
        grid=grid,
        curves=stacked,
        benchmarks=bench.astype(float),
        covariates=covariates,
        strata=strata,
        layout=layout.to_numpy(dtype=object),
        temporal=temporal,
        meta=meta,
    )
