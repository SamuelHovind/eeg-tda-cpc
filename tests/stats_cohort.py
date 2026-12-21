"""A synthetic Stage 9 cohort written straight into the pipeline's file layout (Stage 0 tables,
Stage 3/4/5/6 per-patient files), so the statistics can be tested with planted effects without
running the signal stages.

  effect "none"       readout independent of everything
  effect "unique"     readout rises with the outcome group, independent of the comparators
  effect "classical"  the outcome group drives bm_clustering; the readout is bm_clustering + noise
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.topology.candidates import READOUTS

KEY_PREFIX = "cand_residperm_own_static"
DECISIONS = {"edge_ranking": "residual_perm", "residual_terms": "node", "topology_null": "own",
             "topology_aggregation": "patient_mean", "primary_readout": "n_bars_above_null"}  # fmt: skip
BM = ("bm_amplitude", "bm_suppression", "bm_rel_theta_alpha", "bm_rel_delta", "bm_spectral_entropy",
      "bm_mean_dwpli", "bm_clustering", "bm_log_path_length", "bm_efficiency")  # fmt: skip


def fast(cfg: Config) -> Config:
    s = cfg.stats
    stats = dataclasses.replace(s, n_permutations=199, n_bootstrap=100, n_permutations_lr=49,
                                matching_draws=2, matching_perm_orders=5,
                                classification=dataclasses.replace(s.classification, n_repeats=1))  # fmt: skip
    return dataclasses.replace(cfg, stats=stats, decisions=cfg.decisions.override(**DECISIONS))


def write_cohort(cfg: Config, n: int = 240, effect: str = "none", seed: int = 0,
                 suppressed_share: float = 0.05, size: float = 0.8,
                 surrogates: bool = False) -> Config:  # fmt: skip
    cfg = fast(cfg)
    paths = Paths.from_config(cfg)
    rng = np.random.default_rng(seed)
    pids = [f"SYN{i:04d}" for i in range(n)]
    group = rng.choice(3, size=n, p=[0.40, 0.12, 0.48])
    cpc = np.array(
        [rng.choice([1, 2]) if g == 0 else 3 if g == 1 else rng.choice([4, 5]) for g in group]
    )
    sex = rng.choice(["female", "male"], size=n)
    bm = {c: rng.normal(size=n) for c in BM}
    bm["bm_suppression"] = np.where(rng.random(n) < suppressed_share, 0.8, 0.05 * rng.random(n))
    if effect == "classical":
        bm["bm_clustering"] = bm["bm_clustering"] + size * 1.5 * group
    latent = {"none": rng.normal(size=n), "unique": size * group + rng.normal(size=n),
              "classical": bm["bm_clustering"] + 0.5 * rng.normal(size=n)}[effect]  # fmt: skip
    readout = np.maximum(np.round(latent + 1.5), 0)
    rel = rng.uniform(0.0, 0.6, n)  # halves noise level; nu_edge_reliability = 1 - rel (synthetic)

    for t in (
        paths.patients_table,
        paths.outcomes_table,
        paths.recordings_table,
        paths.split_table,
    ):
        t.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"patient_id": pids, "sex": sex, "eligible": True}).to_parquet(
        paths.patients_table
    )
    pd.DataFrame({"patient_id": pids, "cpc": cpc}).to_parquet(paths.outcomes_table)
    pd.DataFrame({"patient_id": pids, "recording_id": [p + "R" for p in pids], "file_order": 0,
                  "analysed": True, "layout_id": rng.choice(["L1", "L2"], size=n)}).to_parquet(
        paths.recordings_table)  # fmt: skip
    subset = np.where(rng.permutation(n) % 2 == 0, "discovery", "confirmation")
    pd.DataFrame({"patient_id": pids, "subset": subset}).to_parquet(paths.split_table)

    grid = np.linspace(0, 1, 101)
    shape = np.exp(-(((grid - 0.25) / 0.08) ** 2))
    for i, pid in enumerate(pids):
        wid = np.arange(8)
        for f in (paths.connectivity(pid), paths.topology(pid), paths.patient_benchmarks(pid),
                  paths.temporal(pid)):  # fmt: skip
            f.parent.mkdir(parents=True, exist_ok=True)
        z = rng.normal(0, 0.05, (8, 171))
        halves = z[:, None, :] + rng.normal(0, 0.02 + 0.1 * rel[i], (8, 2, 171))
        extra = {"surrogates_theta_alpha": rng.normal(0, 0.05, (8, 4, 171))} if surrogates else {}
        np.savez(paths.connectivity(pid), window_id=wid, z_theta_alpha=z, z_theta_alpha_halves=halves,
                 **extra)  # fmt: skip
        topo = {
            "selected_window_id": wid,
            f"{KEY_PREFIX}_bars": np.array(readout[i]),
            f"{KEY_PREFIX}_excess": (0.1 * readout[i]) * shape + rng.normal(0, 0.05, 101) * shape,
        }
        for r in READOUTS:
            if r != "bars":
                topo[f"{KEY_PREFIX}_{r}"] = np.array(rng.normal())
        if surrogates:  # a surrogate-null window-mean candidate too (chain check tests)
            alt = "cand_residperm_surr_win"
            topo.update({f"{alt}_{r}": topo[f"{KEY_PREFIX}_{r}"] for r in READOUTS})
            topo[f"{alt}_excess"] = topo[f"{KEY_PREFIX}_excess"]
        np.savez(paths.topology(pid), **topo)
        row = {"patient_id": pid, "nu_recorded_min": rng.uniform(10, 60), "nu_frac_unusable": rng.random() * 0.3,
               "nu_edge_noise_sd": rng.uniform(0.01, 0.03), "nu_day": float(rng.choice([1, 2])),
               "nu_edge_reliability": float(1 - rel[i]),
               "nu_beta_rel": rng.uniform(0.05, 0.3), **{c: float(bm[c][i]) for c in BM}}  # fmt: skip
        pd.DataFrame([row]).to_parquet(paths.patient_benchmarks(pid))
        pd.DataFrame([{"patient_id": pid, "sd_auc_excess_h1": rng.random(),
                       "sd_log_path_length": rng.random()}]).to_parquet(paths.temporal(pid))  # fmt: skip
    return cfg
