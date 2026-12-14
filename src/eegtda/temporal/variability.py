"""Window-to-window variability with the estimation noise removed (Stage 5, pipeline v2). Numpy only.

For each selected variability window (decision `variability_window_s`) two readouts are computed,
on the full estimate and on its first / second split halves (Stage 3; odd / even before 2026-12-14):

  auc_excess_h1   area under the excess Betti-1 curve of the rank filtration (Stage 4 readout)
  log_path_length log of the characteristic path length, edge length 1 / dwPLI^2 (Stage 6
                  comparator). Kustermann et al. 2020 use the variance of the path length itself;
                  on the raw scale that variance grows as 1/coupling^2, so weakly coupled
                  patients look more variable for that reason alone. The SD of the log is a
                  relative (scale-free) variability, about the coefficient of variation.

The spread across windows mixes real fluctuation with estimation noise, and the noise depends on
signal quality, so a noisy or suppressed recording would look "more variable" by itself. Per
readout:

  sd_raw     sample SD across windows
  noise_var  mean over windows of (half1 - half2)^2 / 4, the estimation-noise variance of one
             full-window value (each half has half the sub-epochs). NOT VALIDATED for these
             nonlinear readouts: in simulation it was 0.45-0.6 x the true noise variance of the
             excess area, by an amount that depends on signal quality, so the corrected SD keeps
             part of the noise (project note on the independent critique, 2026-12-04). Stage 5 is
             exploratory until this is calibrated.
  sd         sqrt(max(sd_raw^2 - noise_var, 0)), the noise-corrected SD (the readout used)

Windows where a readout is undefined (no connected pair for the path length) are left out of
that readout only.
"""

from __future__ import annotations

import numpy as np

from eegtda.benchmarks.graph_measures import log_path_length, weights
from eegtda.topology.graph_topology import RankNull, window_readouts

READOUTS: tuple[str, ...] = ("auc_excess_h1", "log_path_length")


def window_values(
    z: np.ndarray, grid: np.ndarray, n_levels: int, null: RankNull
) -> dict[str, float]:
    """The two readouts of one window's edge vector."""
    return {
        "auc_excess_h1": float(window_readouts(z, grid, n_levels, null)["auc_excess_h1"]),
        "log_path_length": log_path_length(weights(z)),
    }


def corrected_sd(values: np.ndarray, halves: np.ndarray) -> dict[str, float]:
    """sd_raw, noise_var and the noise-corrected sd; values (n,), halves (n, 2)."""
    v = np.asarray(values, dtype=float)
    h = np.asarray(halves, dtype=float)
    if h.shape != (v.size, 2):
        raise ValueError(f"halves must be ({v.size}, 2), got {h.shape}")
    ok = np.isfinite(v) & np.isfinite(h).all(axis=1)
    if ok.sum() < 2:
        return {"sd_raw": float("nan"), "noise_var": float("nan"), "sd": float("nan")}
    obs = float(np.var(v[ok], ddof=1))
    noise = float(np.mean((h[ok, 0] - h[ok, 1]) ** 2) / 4.0)
    return {
        "sd_raw": float(np.sqrt(obs)),
        "noise_var": noise,
        "sd": float(np.sqrt(max(obs - noise, 0.0))),
    }


def patient_variability(
    z: np.ndarray, halves: np.ndarray, grid: np.ndarray, n_levels: int, null: RankNull
) -> dict[str, float]:
    """Per readout: sd (noise-corrected), sd_raw, noise_var; z (n, E), halves (n, 2, E)."""
    z = np.asarray(z, dtype=float)
    halves = np.asarray(halves, dtype=float)
    if halves.shape != (z.shape[0], 2, z.shape[1]):
        raise ValueError(
            f"halves must have shape {(z.shape[0], 2, z.shape[1])}, got {halves.shape}"
        )
    full = [window_values(row, grid, n_levels, null) for row in z]
    h1 = [window_values(h[0], grid, n_levels, null) for h in halves]
    h2 = [window_values(h[1], grid, n_levels, null) for h in halves]
    out: dict[str, float] = {}
    for name in READOUTS:
        res = corrected_sd(
            np.array([f[name] for f in full]),
            np.column_stack([[a[name] for a in h1], [b[name] for b in h2]]),
        )
        for k, val in res.items():
            out[f"{k}_{name}"] = val
    return out
