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
    pooled network:    pn_* (connectivity/pooled.py) and, for the delay-embedding readout, dl_x
                       (S, 19, T) float16 uV, clean 5 s segments of the same windows, dl_half (S,),
                       dl_spatial and dl_spatial_halves (ordinary measures of how the electrodes
                       differ and relate)
and the window table rewritten with `schemas.window_benchmark_columns(bands)` appended.
Stage 4 reads the primary-scale keys; Stage 5 the `_var` ones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eegtda.benchmarks.signal_measures import signal_measures, spatial_measures
from eegtda.config import Config
from eegtda.connectivity.dwpli import (
    SubEpochDesign,
    design_for,
    dwpli_from_spectra,
    split_halves,
    subepoch_spectra,
)
from eegtda.connectivity.pooled import (
    block_stats,
    choose_windows,
    cross_blocks,
    estimate,
    pair_count,
    patient_network,
    signed_coupling,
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
from eegtda.topology.delay import clean_segments
from eegtda.utils.logging import get_logger
from eegtda.utils.seeds import make_rng
from eegtda.windows.subepochs import str_to_mask, subepoch_plan
from eegtda.windows.windowing import windows_for_minutes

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
    # Milestone 1 pooled patient network: the windows are chosen before the loop
    pn_pos, pn_info = np.array([], dtype=int), {}
    if cfg.connectivity.pooled:
        n_pn = windows_for_minutes(cfg, float(cfg.decisions.get("window_length_s")))
        pn_pos, pn_info = choose_windows(table, primary, n_pn)
    pn_stats: dict[int, dict[str, np.ndarray]] = {}
    pn_cross: dict[int, np.ndarray] = {}
    pn_x: dict[int, np.ndarray] = {}  # the chosen windows themselves, for the signal measures
    pn_seg: dict[int, np.ndarray] = {}  # clean 5 s segments (topology/delay.py)
    pn_power: dict[int, np.ndarray] = {}  # (C, F) summed power of the same sub-epochs
    pn_freqs: np.ndarray | None = None

    # The study uses only the chosen minutes in the primary band. All other windows, the secondary
    # band and the per-window benchmarks serve the old candidates (Stages 4-10) alone.
    legacy = cfg.topology.legacy_candidates
    chosen = set(pn_pos.tolist())
    for pos, row in enumerate(table.itertuples(index=False)):
        if not legacy and pos not in chosen:
            continue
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
        for b in bands if legacy else bands[:1]:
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
            if b == primary and pos in chosen:
                blk = int(cfg.connectivity.pooled_block)
                pn_stats[pos] = block_stats(spec, blk)
                pn_cross[pos], pn_x[pos] = cross_blocks(spec, blk), x
                pn_seg[pos] = clean_segments(
                    x, str_to_mask(str(getattr(row, f"clean_mask_{b}"))), plan.starts,
                    int(round(designs[b].sub_epoch_s * sfreq)), int(round(cfg.delay.segment_s * sfreq)),
                )  # fmt: skip
                pn_power[pos] = (np.abs(spec[: len(spec) // blk * blk]) ** 2).sum(axis=0)
                if pn_freqs is None:
                    f = np.fft.rfftfreq(int(round(designs[b].sub_epoch_s * sfreq)), 1.0 / sfreq)
                    pn_freqs = f[(f >= lims[b][0]) & (f <= lims[b][1])]
            if legacy and b == primary and row.scale == "primary" and cfg.connectivity.n_surrogates > 0:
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
        if not legacy:
            continue
        rec = window_benchmarks(x, sfreq, lims, designs, used_idx, mean_w, primary)
        rec["frac_edges_above_null"], rec["null_gap_ok"] = frac, gap_ok
        for b in bands:
            rec[f"n_used_{b}"] = float(n_used[b][pos])
        bench[pos] = rec

    arrays: dict[str, np.ndarray] = {}
    out_table = table
    if legacy:
        arrays, out_table = _window_arrays(table, bands, primary, z, zh, n_used, surr, bench)
    if pn_pos.size and len(pn_stats) == pn_pos.size and pn_freqs is not None:
        arrays.update(pooled_arrays(cfg, patient_id, table, pn_pos, pn_info,
                                    [pn_stats[p] for p in pn_pos],
                                    [pn_power[p] for p in pn_pos], pn_freqs))
        rng = make_rng(cfg.project.seed, "stage3", patient_id, "pair_count")
        h = (pn_pos.size + 1) // 2  # the same split as patient_network
        parts = {"": pn_pos, "_h0": pn_pos[:h], "_h1": pn_pos[h:]}
        sig = {k: signal_measures([pn_x[p] for p in v], sfreq) for k, v in parts.items()}
        cnt = {k: pair_count(np.concatenate([pn_cross[p] for p in v]), rng) for k, v in parts.items()}
        arrays["pn_signal"] = sig[""]
        arrays["pn_signal_halves"] = np.stack([sig["_h0"], sig["_h1"]])
        arrays["pn_pair_count"] = np.array(cnt[""])
        arrays["pn_pair_count_halves"] = np.array([cnt["_h0"], cnt["_h1"]])  # fmt: skip
        seg = [np.concatenate([pn_seg[p] for p in parts[k]]) for k in ("_h0", "_h1")]
        arrays["dl_x"] = np.concatenate(seg).astype(np.float16)  # relative error < 0.05 %
        arrays["dl_half"] = np.repeat([0, 1], [len(s) for s in seg])
        arrays["dl_spatial"] = spatial_measures(np.concatenate(seg), sfreq)
        arrays["dl_spatial_halves"] = np.stack([spatial_measures(s, sfreq) for s in seg])
    return arrays, out_table


def _window_arrays(table: pd.DataFrame, bands: list[str], primary: str, z: dict, zh: dict, n_used: dict,
                   surr: np.ndarray, bench: list[dict]) -> tuple[dict, pd.DataFrame]:  # fmt: skip
    """Per-window arrays and the window table with benchmark columns (old candidates only)."""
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


def pooled_arrays(cfg: Config, patient_id: str, table: pd.DataFrame, pos: np.ndarray,
                  info: dict[str, float], stats: list[dict[str, np.ndarray]],
                  power: list[np.ndarray], freqs: np.ndarray) -> dict[str, np.ndarray]:  # fmt: skip
    """pn_* arrays: the pooled patient network of the primary band (`ta`) and its sub-bands,
    with balanced surrogates, halves, the signed coupling (whole and halves), each window's own
    estimate (pn_ta_windows: does pooling hold?), the spectrum of power and coupling, and the
    chosen windows' day, span, amplitude and suppression."""
    bins: dict[str, np.ndarray | None] = {"ta": None}
    for name, (lo, hi) in (cfg.connectivity.pooled_subbands or {}).items():
        mask = (freqs >= float(lo)) & (freqs < float(hi))
        if mask.any():
            bins[name] = mask
    rng = make_rng(cfg.project.seed, "stage3", patient_id, "pooled_surrogates")
    pn = patient_network(stats, int(cfg.connectivity.pooled_n_surrogates), rng, bins)
    rows = table.reset_index(drop=True).iloc[pos]
    out = {f"pn_{k}": np.asarray(v, dtype=np.float32 if "surrogates" in k else float)
           for k, v in pn.items()}  # fmt: skip
    out["pn_window_id"] = rows["window_id"].to_numpy(dtype=np.int64)
    out.update({f"pn_{k}": np.array(v) for k, v in info.items()})
    h = (len(stats) + 1) // 2  # the same split as patient_network
    out["pn_ta_signed"] = signed_coupling(stats, power)
    out["pn_ta_signed_halves"] = np.stack([signed_coupling(stats[:h], power[:h]),
                                           signed_coupling(stats[h:], power[h:])])  # fmt: skip
    out["pn_ta_windows"] = np.stack([estimate(**s) for s in stats])
    whole = {k: np.concatenate([s[k] for s in stats]) for k in ("b1", "b2", "ba")}
    out["pn_freqs"] = np.asarray(freqs, dtype=float)
    out["pn_z_by_freq"] = np.array([estimate(**whole, bins=np.arange(freqs.size) == i).mean()
                                    for i in range(freqs.size)])  # fmt: skip
    pw = np.mean(power, axis=0)
    out["pn_power_by_freq"] = (pw / pw.sum(axis=1, keepdims=True)).mean(axis=0)
    for col, key in (("days_from_arrest", "pn_day"), ("amplitude_rms_uv", "pn_amplitude"),
                     ("suppression_fraction", "pn_suppression")):  # fmt: skip
        out[key] = np.array(float(rows[col].astype(float).mean()) if col in rows else np.nan)
    return out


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
    if not cfg.topology.legacy_candidates:
        # Stage 2's table is left alone: interrupted while rewriting it, a restart could not recover
        log.info("Stage 3 %s: pooled network from %d window(s)", patient_id, len(arrays.get("pn_window_id", [])))
        return
    out_table.to_parquet(src, index=False)
    prim = out_table["scale"] == "primary"
    primary = bands_in_order(cfg)[0]
    log.info(
        "Stage 3 %s: %d primary window(s), %d usable in %s; median share of edges above null %.3f",
        patient_id, int(prim.sum()), int(out_table.loc[prim, f"usable_{primary}"].sum()), primary,
        float(np.nanmedian(out_table.loc[prim, "frac_edges_above_null"])) if prim.any() else float("nan"),
    )  # fmt: skip
