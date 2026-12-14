"""Stage 3 entry point (per patient), pipeline v2: connectivity per window and band.

For every window of the Stage 2 table (both scales) and every band in `connectivity.bands_hz`:
  1. re-reference exactly as Stage 2 did and rebuild the band's sub-epoch grid (it must match the
     table: if `sub_epoch_design` or `clean_subepoch_fraction` changed, rerun Stage 2);
  2. if the window is usable for the band, take its clean sub-epochs (decision
     `subepoch_count_rule`: all clean ones, or exactly K as a seeded random subset);
  3. debiased wPLI^2 from them -> 171-edge vector; the same from the first and the second half of
     the used sub-epochs in time, with no shared samples (dwpli.split_halves; reliability and
     noise estimates downstream). Until 2026-12-14 the halves were odd/even sub-epochs, whose noise
     correlates under 50 % overlap for rhythmic signals;
  4. primary band, primary scale only: within-window surrogate null (connectivity/surrogate_null.py,
     blocks of `connectivity.surrogate_block_s`): share of edges above the pooled 95th percentile
     of the per-pair surrogates (edge QC), and the SHARED-sign surrogate edge vectors kept for
     Stage 4's surrogate topology null;
  5. window benchmarks (connectivity/window_benchmarks.py) from the same sub-epochs.

Output `Paths.connectivity(pid)` (.npz), rows aligned with the window table, NaN where unusable:
    primary scale:     window_id, z_{band}, z_{band}_halves, usable_{band}, n_used_{band},
                       surrogates_{primary band} (n_windows, n_surrogates, n_edges) float32:
                       the shared-sign surrogate edge vectors, for Stage 4's surrogate null
    variability scale: window_id_var, z_{band}_var, z_{band}_var_halves, usable_{band}_var,
                       n_used_{band}_var
and the window table rewritten with `schemas.window_benchmark_columns(bands)` appended.
Stage 4 reads the primary-scale keys; Stage 5 the `_var` ones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eegtda.config import Config
from eegtda.connectivity.dwpli import (
    SubEpochDesign,
    design_for,
    dwpli_from_spectra,
    split_halves,
    subepoch_spectra,
)
from eegtda.connectivity.surrogate_null import (
    block_for,
    fraction_above,
    min_gap_for,
    surrogate_null,
)
from eegtda.connectivity.window_benchmarks import window_benchmarks
from eegtda.paths import Paths
from eegtda.preprocessing.harmonize import apply_reference, load_harmonized
from eegtda.schemas import N_CHANNELS, window_benchmark_columns
from eegtda.utils.logging import get_logger
from eegtda.utils.seeds import make_rng
from eegtda.windows.subepochs import str_to_mask, subepoch_plan

log = get_logger("connectivity.stage")
RULES = ("all_clean", "fixed_k")


def bands_in_order(cfg: Config) -> list[str]:
    primary = str(cfg.decisions.get("band"))
    bands = list(cfg.connectivity.bands_hz)
    if primary not in bands:
        raise ValueError(f"primary band {primary!r} not in connectivity.bands_hz {bands}")
    return [primary] + [b for b in bands if b != primary]


def choose_subepochs(clean: np.ndarray, k: int, rule: str, rng: np.random.Generator) -> np.ndarray:
    """Sub-epoch positions (time order) that enter the estimate."""
    idx = np.flatnonzero(np.asarray(clean, dtype=bool))
    if idx.size < k:
        raise ValueError(f"window has {idx.size} clean sub-epochs, needs {k}")
    if rule == "all_clean":
        return idx
    if rule == "fixed_k":
        return np.sort(rng.choice(idx, size=k, replace=False))
    raise ValueError(f"unknown subepoch_count_rule {rule!r}; options {RULES}")


def window_connectivity(
    x: np.ndarray,
    sfreq: float,
    band_hz: tuple[float, float],
    design: SubEpochDesign,
    used: np.ndarray,
    taper: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(edges, halves (2, E), spectra) for one re-referenced window and band. The halves are the
    first and the second half of the used sub-epochs in time, sharing no samples."""
    iu = np.triu_indices(x.shape[0], k=1)
    spec = subepoch_spectra(x, sfreq, band_hz, design, used, taper)
    z = dwpli_from_spectra(spec)[iu]
    first, second = split_halves(np.asarray(used), min_gap_for(design.overlap))
    halves = np.stack([dwpli_from_spectra(spec[first])[iu], dwpli_from_spectra(spec[second])[iu]])
    return z, halves, spec


def connectivity_for_patient(
    cfg: Config, patient_id: str, table: pd.DataFrame
) -> tuple[dict, pd.DataFrame]:
    """Arrays for the .npz and the window table with benchmark columns appended."""
    scheme = str(cfg.decisions.get("reference"))
    rule = str(cfg.decisions.get("subepoch_count_rule"))
    if rule not in RULES:
        raise ValueError(f"unknown subepoch_count_rule {rule!r}; options {RULES}")
    bands = bands_in_order(cfg)
    primary = bands[0]
    lims = {
        b: (float(cfg.connectivity.bands_hz[b][0]), float(cfg.connectivity.bands_hz[b][1]))
        for b in bands
    }
    designs = {b: design_for(cfg, b) for b in bands}
    taper = cfg.connectivity.taper
    n_edges = N_CHANNELS * (N_CHANNELS - 1) // 2

    n = len(table)
    z = {b: np.full((n, n_edges), np.nan) for b in bands}
    zh = {b: np.full((n, 2, n_edges), np.nan) for b in bands}
    n_used = {b: np.zeros(n, dtype=np.int64) for b in bands}
    n_surr = int(cfg.connectivity.n_surrogates)
    surr = np.full((n, n_surr, n_edges), np.nan, dtype=np.float32)  # primary band, primary scale
    bench: list[dict[str, float]] = [{} for _ in range(n)]
    cache: dict[str, tuple[np.ndarray, float]] = {}

    for pos, row in enumerate(table.itertuples(index=False)):
        rid = str(row.recording_id)
        if rid not in cache:
            data, meta = load_harmonized(cfg, rid)
            cache = {rid: (data, float(meta["sfreq_hz"]))}  # one recording in memory at a time
        data, sfreq = cache[rid]
        s0, length = int(row.start_sample), int(row.n_samples)
        x = apply_reference(np.asarray(data[:, s0 : s0 + length], dtype=np.float64), scheme)
        used_idx: dict[str, np.ndarray] = {}
        mean_w: dict[str, float] = {}
        frac, gap_ok = float("nan"), float("nan")
        for b in bands:
            plan = subepoch_plan(cfg, b, length, sfreq)
            if plan.n_max != int(getattr(row, f"n_subepochs_{b}")) or plan.k != int(
                getattr(row, f"k_{b}")
            ):
                raise ValueError(
                    f"{patient_id}: sub-epoch grid for {b} differs from the Stage 2 table "
                    "(sub_epoch_design or clean_subepoch_fraction changed?); rerun Stage 2"
                )
            if not bool(getattr(row, f"usable_{b}")):
                continue
            rng = make_rng(cfg.project.seed, "stage3", patient_id, int(row.window_id), b, "select")
            used = choose_subepochs(
                str_to_mask(str(getattr(row, f"clean_mask_{b}"))), plan.k, rule, rng
            )
            zz, hh, spec = window_connectivity(x, sfreq, lims[b], designs[b], used, taper)
            z[b][pos], zh[b][pos], n_used[b][pos] = zz, hh, used.size
            used_idx[b], mean_w[b] = used, float(zz.mean())
            if b == primary and row.scale == "primary" and cfg.connectivity.n_surrogates > 0:
                srng = make_rng(
                    cfg.project.seed, "stage3", patient_id, int(row.window_id), b, "surrogate"
                )
                block = block_for(cfg.connectivity.surrogate_block_s, designs[b].sub_epoch_s,
                                  designs[b].overlap)  # fmt: skip
                res = surrogate_null(
                    spec, cfg.connectivity.n_surrogates, srng, designs[b].overlap,
                    cfg.connectivity.surrogate_method, block,
                )  # fmt: skip
                frac, gap_ok = fraction_above(zz, float(res["q95"])), float(bool(res["gap_ok"]))
                surr[pos] = np.asarray(res.get("shared", res["null"]), dtype=np.float32)
        rec = window_benchmarks(x, sfreq, lims, designs, used_idx, mean_w, primary)
        rec["frac_edges_above_null"], rec["null_gap_ok"] = frac, gap_ok
        for b in bands:
            rec[f"n_used_{b}"] = float(n_used[b][pos])
        bench[pos] = rec

    cols = list(window_benchmark_columns(bands))
    bench_df = pd.DataFrame(bench, columns=cols, index=table.index)
    for b in bands:
        bench_df[f"n_used_{b}"] = n_used[b]
    out_table = pd.concat(
        [table.drop(columns=[c for c in cols if c in table.columns]), bench_df], axis=1
    )

    arrays: dict[str, np.ndarray] = {}
    for scale, suffix in (("primary", ""), ("variability", "_var")):
        m = (table["scale"] == scale).to_numpy()
        arrays[f"window_id{suffix}"] = table["window_id"].to_numpy(dtype=np.int64)[m]
        for b in bands:
            arrays[f"z_{b}{suffix}"] = z[b][m]
            arrays[f"z_{b}{suffix}_halves"] = zh[b][m]
            arrays[f"usable_{b}{suffix}"] = table[f"usable_{b}"].to_numpy(dtype=bool)[m]
            arrays[f"n_used_{b}{suffix}"] = n_used[b][m]
    # the surrogate edge vectors themselves (Stage 4 surrogate null): primary band, 60 s windows
    m = (table["scale"] == "primary").to_numpy()
    arrays[f"surrogates_{primary}"] = surr[m]
    return arrays, out_table


def run(cfg: Config, patient_id: str | None = None) -> None:
    assert patient_id is not None, "per-patient stage"
    paths = Paths.from_config(cfg)
    src = paths.windows(patient_id)
    if not src.exists():
        raise FileNotFoundError(f"Stage 2 output missing for {patient_id}: {src}")
    table = pd.read_parquet(src)
    arrays, out_table = connectivity_for_patient(cfg, patient_id, table)
    dst = paths.connectivity(patient_id)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **arrays)
    out_table.to_parquet(src, index=False)
    prim = out_table["scale"] == "primary"
    primary = bands_in_order(cfg)[0]
    log.info(
        "Stage 3 %s: %d primary window(s), %d usable in %s; median share of edges above null %.3f",
        patient_id, int(prim.sum()), int(out_table.loc[prim, f"usable_{primary}"].sum()), primary,
        float(np.nanmedian(out_table.loc[prim, "frac_edges_above_null"])) if prim.any() else float("nan"),
    )  # fmt: skip
