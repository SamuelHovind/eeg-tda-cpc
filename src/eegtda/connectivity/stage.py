"""Stage 3 (per patient): from the chosen minutes, the coupling network and the clean 5 s pieces.

Every patient contributes the same number of minutes, close together in time (pooled.choose_windows).
Output `Paths.connectivity(pid)` (.npz):
  pn_{ta,theta,alpha,delta}_*       network (171 edges) of 4-13, 4-8, 8-13 and 1-4 Hz with surrogates and halves
  pn_signal*, pn_pair_count*, ...   ordinary measures and facts about the minutes
  dl_x, dl_half                     clean 5 s segments (S, 19, T) float16 uV and the half each belongs to
  dl_x10, dl_half10                 the same in segments of 10 s, for an exploratory test
  dl_spatial*                       (signal part) ordinary measures of how the electrodes differ and relate
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eegtda.benchmarks.signal_measures import signal_measures
from eegtda.config import Config
from eegtda.connectivity.pooled import (
    block_stats,
    choose_windows,
    cross_blocks,
    estimate,
    pair_count,
    patient_network,
    signed_coupling,
    subepoch_spectra,
)
from eegtda.paths import Paths
from eegtda.preprocessing.harmonize import apply_reference, load_harmonized
from eegtda.topology.delay import clean_segments
from eegtda.topology.one_electrode import LONG_PIECE_S
from eegtda.utils.files import save_npz
from eegtda.utils.seeds import make_rng
from eegtda.windows.subepochs import segment_starts, str_to_mask, subepoch_plan
from eegtda.windows.windowing import windows_for_minutes


def pick(clean: np.ndarray, most: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """At most `most` clean pieces in time order, a whole number of blocks: every minute then gives the
    same amount of data, and so the same noise."""
    idx = np.flatnonzero(clean)
    return np.sort(rng.choice(idx, size=min(most, idx.size) // block * block, replace=False))


def delta_pieces(clean: np.ndarray, starts: np.ndarray, n_seg: int, n: int, length: int) -> tuple[np.ndarray, np.ndarray]:
    """(starts, clean) of the longer pieces for delta: clean when every short piece touching it is."""
    s = segment_starts(n, length, 0.5)
    return s, np.array([clean[(starts < a + length) & (starts + n_seg > a)].all() for a in s])


def connectivity_for_patient(cfg: Config, patient_id: str, table: pd.DataFrame) -> dict[str, np.ndarray]:
    """The arrays of the .npz; {} if the patient has too few usable minutes."""
    pos, info = choose_windows(table, windows_for_minutes(cfg))
    if not pos.size:
        return {}
    c, blk = cfg.connectivity, cfg.connectivity.block
    band = (float(c.band_hz[0]), float(c.band_hz[1]))
    rows = table.reset_index(drop=True).iloc[pos]
    stats, delta, power, cross, segs, long_segs, freqs = [], [], [], [], [], [], np.empty(0)
    data, sfreq, loaded = np.empty(0), 0.0, ""
    for row in rows.itertuples(index=False):
        if str(row.recording_id) != loaded:  # one recording in memory at a time
            loaded = str(row.recording_id)
            data, meta = load_harmonized(cfg, loaded)
            sfreq = float(meta["sfreq_hz"])
        s0, n = int(row.start_sample), int(row.n_samples)
        x = apply_reference(np.asarray(data[:, s0 : s0 + n], dtype=np.float64), cfg.preprocessing.reference)
        plan, clean = subepoch_plan(cfg, n, sfreq), str_to_mask(str(row.clean_mask))
        rng = make_rng(cfg.project.seed, "stage3", patient_id, int(row.window_id), "pieces")
        used = pick(clean, plan.k, blk, rng)
        spec, freqs = subepoch_spectra(x, sfreq, band, plan.n_seg, plan.starts[used])
        long = int(round(c.delta_piece_s * sfreq))
        ds, dc = delta_pieces(clean, plan.starts, plan.n_seg, n, long)
        du = pick(dc, int(0.85 * dc.size), blk, rng)
        if du.size:
            delta.append(block_stats(subepoch_spectra(x, sfreq, (c.delta_hz[0], c.delta_hz[1]), long, ds[du])[0], blk))
        stats.append(block_stats(spec, blk))
        cross.append(cross_blocks(spec, blk))
        power.append((np.abs(spec) ** 2).sum(axis=0))
        segs.append(clean_segments(x, clean, plan.starts, plan.n_seg, int(round(cfg.delay.segment_s * sfreq))))
        long_segs.append(clean_segments(x, clean, plan.starts, plan.n_seg, int(round(LONG_PIECE_S * sfreq))))
    out = network_arrays(cfg, patient_id, rows, info, stats, power, freqs, delta)
    h = (len(pos) + 1) // 2  # the same split as patient_network
    parts = (slice(None), slice(0, h), slice(h, None))
    rng = make_rng(cfg.project.seed, "stage3", patient_id, "pair_count")
    cnt = [pair_count(np.concatenate(cross[p]), rng) for p in parts]
    seg = [np.concatenate(segs[p]) for p in parts]
    sig, spatial = zip(*(signal_measures(s, sfreq) for s in seg))
    for key, v in (("pn_signal", sig), ("pn_pair_count", cnt), ("dl_spatial", spatial)):
        out[key], out[f"{key}_halves"] = np.array(v[0]), np.array(v[1:])
    if len(seg[0]):
        sd = np.median(seg[0].std(axis=2), axis=0)  # per electrode
        out["pn_loudest"] = sd.max() / np.maximum(np.median(sd), 1e-9)
    out["dl_x"] = seg[0].astype(np.float16)  # relative error < 0.05 %
    out["dl_half"] = np.repeat([0, 1], [len(s) for s in seg[1:]])
    out["dl_x10"] = np.concatenate(long_segs).astype(np.float16)
    out["dl_half10"] = np.repeat([0, 1], [sum(len(s) for s in long_segs[p]) for p in parts[1:]])
    return out


def network_arrays(cfg: Config, patient_id: str, rows: pd.DataFrame, info: dict[str, float],
                   stats: list[dict[str, np.ndarray]], power: list[np.ndarray],
                   freqs: np.ndarray, delta: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:  # fmt: skip
    """pn_* arrays: networks with surrogates and halves, the signed coupling, each minute's own
    estimate, the spectrum of power and coupling, and the minutes' day, span, amplitude, suppression."""
    bins: dict[str, np.ndarray | None] = {"ta": None}
    top = float(cfg.connectivity.band_hz[1])  # the last band keeps its upper edge, as the whole band does
    bins.update({k: (freqs >= float(lo)) & ((freqs < float(hi)) | ((float(hi) == top) & np.isclose(freqs, top)))
                 for k, (lo, hi) in cfg.connectivity.subbands_hz.items()})  # fmt: skip
    rng = make_rng(cfg.project.seed, "stage3", patient_id, "pooled_surrogates")
    pn = patient_network(stats, cfg.connectivity.n_surrogates, rng, bins)
    d2 = (len(delta) + 1) // 2  # both halves need 4 blocks for surrogates that differ
    if min((sum(len(s["b1"]) for s in p) for p in (delta[:d2], delta[d2:])), default=0) >= 4:
        dn = patient_network(delta, cfg.connectivity.n_surrogates, rng, {"delta": None})
        pn.update({k: v for k, v in dn.items() if k != "n_blocks"})
    out = {f"pn_{k}": np.asarray(v, dtype=np.float32 if "surrogates" in k else float) for k, v in pn.items()}
    out["pn_window_id"] = rows["window_id"].to_numpy(dtype=np.int64)
    out.update({f"pn_{k}": np.array(v) for k, v in info.items()})
    h = (len(stats) + 1) // 2
    out["pn_ta_signed"] = signed_coupling(stats, power)
    out["pn_ta_signed_halves"] = np.stack([signed_coupling(stats[:h], power[:h]), signed_coupling(stats[h:], power[h:])])
    out["pn_ta_windows"] = np.stack([estimate(**s) for s in stats])
    whole = {k: np.concatenate([s[k] for s in stats]) for k in ("b1", "b2", "ba")}
    out["pn_freqs"] = np.asarray(freqs, dtype=float)
    out["pn_z_by_freq"] = np.array([estimate(**whole, bins=np.arange(freqs.size) == i).mean() for i in range(freqs.size)])
    pw = np.mean(power, axis=0)
    out["pn_power_by_freq"] = (pw / pw.sum(axis=1, keepdims=True)).mean(axis=0)
    halves = (rows.iloc[:h], rows.iloc[h:])
    for col, key in (("days_from_arrest", "pn_day"), ("amplitude_rms_uv", "pn_amplitude"), ("suppression_fraction", "pn_suppression")):
        out[key] = np.array(float(rows[col].astype(float).mean()))
        out[f"{key}_halves"] = np.array([float(r[col].astype(float).mean()) for r in halves])
    span = [float(r["stop_s"].iloc[-1] - r["start_s"].iloc[0]) / 60 for r in halves]
    out["pn_span_min_halves"] = np.array(span) if info["n_recordings"] == 1 else np.full(2, np.nan)
    return out


def run(cfg: Config, patient_id: str | None = None) -> None:
    assert patient_id is not None, "per-patient stage"
    paths = Paths.from_config(cfg)
    save_npz(paths.connectivity(patient_id),
             connectivity_for_patient(cfg, patient_id, pd.read_parquet(paths.windows(patient_id))))  # fmt: skip
