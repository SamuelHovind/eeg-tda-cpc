"""Stage 6 (pipeline v2): one row per patient of classical benchmarks and nuisance covariates.

Everything is computed on exactly the windows Stage 4 used (`selected_window_id` in the topology
file), so topology and benchmarks describe the same data. A patient Stage 4 excluded (too few
usable windows) is excluded here too. The list is deliberately short (docs/pipeline_v2.md):
TDA is the main analysis, the benchmarks are the standard comparators of similar studies.

Column prefixes:
    nu_  nuisance covariates: ways the data can mislead (recording length, artifacts, estimation
         noise, timing). They adjust the models and feed the pilot checks; they are not
         comparators.
    bm_  classical comparators (added one at a time).

Nuisance covariates (all outcome-blind):
    nu_recorded_min    recorded minutes of the patient's windowed recordings (sidecar sample
                       counts / rate; the EDF header duration if the sidecar has none)
    nu_frac_unusable   share of the patient's primary-scale windows NOT usable in the primary band
                       (artifact burden; recordings that Stage 1 did not harmonize are not counted)
    nu_edge_noise_sd   estimation noise of one edge in one selected window, in dwPLI^2 units:
                       sqrt(mean over selected windows and edges of (half1 - half2)^2 / 4).
                       Approximate: about 1.3 x too large in SD for weak edges (the null SD scales
                       as 1/K), close for coupled ones; at fixed K it moves little with the
                       signal-to-noise ratio (15 % over a 64-fold range in simulation, 2026-12-04)
    nu_edge_reliability  edge-profile reliability of the patient-mean edge vector: Spearman-Brown
                       corrected correlation over the 171 edges between the mean of the first-half
                       and of the second-half estimates (topology/matching.py). Tracks the
                       signal-to-noise ratio (0.44 -> 0.99 over in-band SNR 1/4 -> 16 in simulation)
                       and how structured the coupling is; Stage 9 adjuster and matching basis
    nu_day             mean days_from_arrest of the selected windows
    nu_beta_rel        mean 13-30 Hz relative power of the selected windows: sedation proxy, used
                       only by the Stage 9 sedation sensitivity analysis

Classical comparators (mean over the selected windows):
    bm_amplitude       Stage 3 amplitude_uv: median over channels of the SD over the used
                       sub-epochs (primary band), in uV
    bm_suppression     Stage 2 suppression_fraction: share of the window in suppression (under
                       10 uV peak-to-peak over 0.25 s, for at least 0.5 s, in the channels the
                       decision background_channel_rule requires); the complement of the
                       background continuity index
    bm_rel_{band}      Stage 3 band_power_rel_{band}: power in the band relative to 1-45 Hz, mean
                       over channels; a selected window that is unusable for that band (possible
                       for a secondary band) is skipped for that column only
    bm_spectral_entropy  Stage 3 spectral_entropy: normalized Shannon entropy of the 1-45 Hz
                       power spectrum, mean over channels (1 = flat spectrum)
Connectivity comparators (primary band; definitions in benchmarks/graph_measures.py):
    bm_mean_dwpli      mean dwPLI^2 over the 171 edges, as estimated (not clipped: the debiased
                       estimator is unbiased around 0, clipping would push the mean up)
    bm_clustering      weighted clustering coefficient (Onnela, BCT convention)
    bm_log_path_length mean over windows of log(characteristic path length), edge length
                       1 / dwPLI^2 (log: path length scales as 1/coupling and is right-skewed
                       when weights are near 0; see graph_measures.log_path_length)
    bm_efficiency      global efficiency, edge length 1 / dwPLI^2
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from eegtda.benchmarks.graph_measures import window_graph_measures
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.schemas import window_benchmark_columns
from eegtda.topology.matching import edge_profile_reliability

NUISANCE_COLUMNS: tuple[str, ...] = (
    "nu_recorded_min",
    "nu_frac_unusable",
    "nu_edge_noise_sd",
    "nu_edge_reliability",
    "nu_day",
    "nu_beta_rel",
)
GRAPH_COLUMNS: tuple[str, ...] = (
    "bm_mean_dwpli",
    "bm_clustering",
    "bm_log_path_length",
    "bm_efficiency",
)


def benchmark_columns(bands: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """All bm_ columns in order: quantitative EEG (one relative power per band), then connectivity."""
    return (
        "bm_amplitude",
        "bm_suppression",
        *(f"bm_rel_{b}" for b in bands),
        "bm_spectral_entropy",
        *GRAPH_COLUMNS,
    )


@dataclass(frozen=True)
class PatientInputs:
    patient_id: str
    primary_band: str
    bands: tuple[str, ...]  # connectivity.bands_hz, primary first
    windows: pd.DataFrame  # the full Stage 2/3 window table of the patient
    selected: pd.DataFrame  # the rows Stage 4 used, in window_id order
    connectivity: dict[str, np.ndarray]  # Stage 3 arrays
    recordings: pd.DataFrame  # the patient's rows of the Stage 0 recordings table


def load_inputs(cfg: Config, patient_id: str) -> PatientInputs | None:
    """Inputs for one patient, or None if Stage 4 excluded the patient."""
    paths = Paths.from_config(cfg)
    topo = paths.topology(patient_id)
    if not topo.exists():
        if topo.with_suffix(".excluded.json").exists():
            return None
        raise FileNotFoundError(
            f"Stage 4 output missing for {patient_id}: run Stage 4 first ({topo})"
        )
    with np.load(topo) as npz:
        selected_ids = np.asarray(npz["selected_window_id"], dtype=np.int64)
    windows = pd.read_parquet(paths.windows(patient_id))
    band = str(cfg.decisions.get("band"))
    bands = (band, *(b for b in cfg.connectivity.bands_hz if b != band))
    optional = {"power_rel_beta"}  # added later; older Stage 3 tables give nu_beta_rel = NaN
    missing = [c for c in window_benchmark_columns(bands)
               if c not in windows.columns and c not in optional]  # fmt: skip
    if missing:
        raise ValueError(
            f"{patient_id}: the window table lacks Stage 3 columns {missing}; rerun Stage 3 (and Stage 4)"
        )
    with np.load(paths.connectivity(patient_id)) as npz:
        conn = {k: npz[k] for k in npz.files}
    sel = windows[windows["window_id"].isin(selected_ids)].sort_values("window_id")
    if len(sel) != selected_ids.size or not (sel["scale"] == "primary").all():
        raise ValueError(
            f"{patient_id}: Stage 4 selected windows that are not primary windows of the table"
        )
    rec = pd.read_parquet(paths.recordings_table)
    rec = rec[rec["patient_id"] == patient_id]
    return PatientInputs(patient_id, band, bands, windows, sel.reset_index(drop=True), conn, rec)


def _selected_rows(inp: PatientInputs) -> np.ndarray:
    """Positions of the selected windows in the Stage 3 primary-scale arrays."""
    ids = inp.connectivity["window_id"]
    pos = {int(w): i for i, w in enumerate(ids)}
    return np.array([pos[int(w)] for w in inp.selected["window_id"]], dtype=np.int64)


def edge_noise_sd(halves: np.ndarray) -> float:
    """sqrt(mean of (half1 - half2)^2 / 4) over windows and edges; halves (n_windows, 2, n_edges)."""
    h = np.asarray(halves, dtype=float)
    if h.ndim != 3 or h.shape[1] != 2:
        raise ValueError(f"halves must be (n_windows, 2, n_edges), got {h.shape}")
    if not np.isfinite(h).all():
        raise ValueError("halves of the selected windows must be finite")
    return float(np.sqrt(np.mean((h[:, 0] - h[:, 1]) ** 2) / 4.0))


def recorded_minutes(recordings: pd.DataFrame, recording_ids: set[str]) -> float:
    rec = recordings[recordings["recording_id"].astype(str).isin(recording_ids)]
    dur = (
        rec["json_duration_s"]
        .astype(float)
        .where(rec["json_duration_s"].notna(), rec["edf_duration_s"])
    )
    return float(dur.astype(float).sum() / 60.0)


def nuisance_covariates(inp: PatientInputs) -> dict[str, float]:
    prim = inp.windows[inp.windows["scale"] == "primary"]
    usable = prim[f"usable_{inp.primary_band}"].astype(bool)
    halves = inp.connectivity[f"z_{inp.primary_band}_halves"][_selected_rows(inp)]
    return {
        "nu_recorded_min": recorded_minutes(
            inp.recordings, set(inp.windows["recording_id"].astype(str))
        ),
        "nu_frac_unusable": float(1.0 - usable.mean()) if len(prim) else float("nan"),
        "nu_edge_noise_sd": edge_noise_sd(halves),
        "nu_edge_reliability": edge_profile_reliability(halves),
        "nu_day": float(inp.selected["days_from_arrest"].astype(float).mean()),
        "nu_beta_rel": (
            float(np.nanmean(inp.selected["power_rel_beta"].astype(float)))
            if "power_rel_beta" in inp.selected
            and np.isfinite(inp.selected["power_rel_beta"].astype(float)).any()
            else float("nan")
        ),
    }


def window_table_benchmarks(
    selected: pd.DataFrame, bands: list[str] | tuple[str, ...]
) -> dict[str, float]:
    """Quantitative EEG comparators from the window table rows of the selected windows."""

    def mean(col: str) -> float:
        v = selected[col].astype(float).to_numpy()
        return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")

    out = {"bm_amplitude": mean("amplitude_uv"), "bm_suppression": mean("suppression_fraction")}
    for b in bands:
        out[f"bm_rel_{b}"] = mean(f"band_power_rel_{b}")
    out["bm_spectral_entropy"] = mean("spectral_entropy")
    return out


def _nanmean(values: list[float]) -> float:
    v = np.asarray(values, dtype=float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def graph_benchmarks(inp: PatientInputs) -> dict[str, float]:
    """Mean over the selected windows of mean dwPLI^2 and the window graph measures (primary band)."""
    z = inp.connectivity[f"z_{inp.primary_band}"][_selected_rows(inp)]
    per = [window_graph_measures(row) for row in z]
    return {
        "bm_mean_dwpli": float(z.mean()),
        "bm_clustering": float(np.mean([p["clustering"] for p in per])),
        "bm_log_path_length": _nanmean([p["log_path_length"] for p in per]),
        "bm_efficiency": float(np.mean([p["efficiency"] for p in per])),
    }


def build_patient_benchmarks(cfg: Config, patient_id: str) -> pd.DataFrame | dict:
    """One-row frame (patient_id + nu_* [+ bm_*]), or {'excluded': ...} if Stage 4 excluded the patient."""
    inp = load_inputs(cfg, patient_id)
    if inp is None:
        marker = Paths.from_config(cfg).topology(patient_id).with_suffix(".excluded.json")
        return {"excluded": json.loads(marker.read_text(encoding="utf-8"))}
    row: dict[str, float | str] = {"patient_id": patient_id}
    row.update(nuisance_covariates(inp))
    row.update(window_table_benchmarks(inp.selected, inp.bands))
    row.update(graph_benchmarks(inp))
    return pd.DataFrame([row])
