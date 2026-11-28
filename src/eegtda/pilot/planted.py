"""Stage 7 test 11: would each candidate find a loop if there were one?  (outcome-blind)

A chordless ring of 4 electrodes is planted into real pilot windows: 4 electrodes at random,
taken in angular order around their centre (so the two diagonals are the chords), and the 4 ring
edges raised by k x the window's estimation-noise SD (split halves: sqrt(mean((h1 - h2)^2) / 4),
as Stage 6 nu_edge_noise_sd). The background is the patient's real coupling and noise, so the
answer includes everything the data do to a loop: electrode levels, skew, real structure.

  win     planted_windows_per_patient random windows per patient and strength, each its own ring
  static  the same ring planted in every selected window, then the patient-mean vector

Detection = at least one H1 bar above the candidate's own null (the `bars` readout > 0), against
the same windows unplanted (the false rate). Also the mean change in the area and the longest
bar, in units of the readout's between-patient SD, for the readouts that are not counts. Only the
own nulls: the surrogate null is built from the unplanted surrogates and is checked separately.
"""

from __future__ import annotations

import numpy as np

from eegtda.config import Config
from eegtda.pilot.common import PatientInputs, mean_se, rate
from eegtda.topology import stage as stage4
from eegtda.topology.candidates import CANDIDATE_RANKINGS, h1_readouts
from eegtda.topology.graph_topology import SCALP_XY, perm_null, ranking_input
from eegtda.utils.seeds import make_rng

N, E = 19, 171
IU = np.triu_indices(N, 1)
EDGE = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(*IU))}


def ring_edges(rng: np.random.Generator, size: int = 4) -> np.ndarray:
    nodes = rng.choice(N, size, replace=False)
    c = SCALP_XY[nodes].mean(axis=0)
    ang = np.arctan2(SCALP_XY[nodes, 1] - c[1], SCALP_XY[nodes, 0] - c[0])
    ring = nodes[np.argsort(ang)]
    out = []
    for k in range(size):
        a, b = int(ring[k]), int(ring[(k + 1) % size])
        out.append(EDGE[(min(a, b), max(a, b))])
    return np.array(out)


def window_noise_sd(inp: PatientInputs) -> np.ndarray:
    if inp.halves is None or not np.isfinite(inp.halves).all():
        r = inp.z - np.median(inp.z, axis=1, keepdims=True)  # fallback: robust spread
        return 1.4826 * np.median(np.abs(r), axis=1)
    d = inp.halves[:, 0] - inp.halves[:, 1]
    return np.sqrt(np.mean(d**2, axis=1) / 4)


def _readouts(v, tag, grid, n_levels, nulls, n_perm, rng) -> dict:
    ranking, distance = CANDIDATE_RANKINGS[tag]
    null = (
        perm_null(v, grid, n_levels, n_perm, rng, distance, h1_only=True)
        if ranking == "residual_perm"
        else nulls[tag]
    )
    return h1_readouts(ranking_input(v, ranking, distance), grid, null)


def planted_report(cfg: Config, inputs) -> dict:  # noqa: ANN001 (iterable of PatientInputs)
    s = stage4.settings(cfg)
    grid, n_levels = s["grid"], s["n_levels"]
    nulls = stage4._fixed_nulls(
        N, tuple(grid), n_levels, cfg.topology.rank_null_orders, cfg.project.seed
    )
    pt = cfg.pilot_tests
    strengths = [float(k) for k in pt.planted_strengths_sd]
    rec: dict = {}  # (tag, agg, k) -> {"hit": [], "base": [], "d_auc": [], "d_max": []}
    pats = list(inputs)
    for i, inp in enumerate(pats):
        rng = make_rng(cfg.project.seed, "stage7", "planted", i)
        sd = window_noise_sd(inp)
        w = len(inp.z)
        for tag in CANDIDATE_RANKINGS:
            base_static = _readouts(
                inp.z.mean(axis=0), tag, grid, n_levels, nulls, cfg.topology.perm_null_orders, rng
            )
            for k in strengths:
                for wi in rng.choice(w, min(pt.planted_windows_per_patient, w), replace=False):
                    base = _readouts(
                        inp.z[wi], tag, grid, n_levels, nulls, cfg.topology.perm_null_orders, rng
                    )
                    v = inp.z[wi].copy()
                    v[ring_edges(rng)] += k * sd[wi]
                    out = _readouts(
                        v, tag, grid, n_levels, nulls, cfg.topology.perm_null_orders, rng
                    )
                    d = rec.setdefault(
                        (tag, "win", k), {"hit": [], "base": [], "d_auc": [], "d_max": []}
                    )
                    d["hit"].append(float(out["bars"]) > 0)
                    d["base"].append(float(base["bars"]) > 0)
                    d["d_auc"].append(float(out["auc"]) - float(base["auc"]))
                    d["d_max"].append(float(out["maxpers"]) - float(base["maxpers"]))
                zz = inp.z.copy()
                zz[:, ring_edges(rng)] += k * sd[:, None]
                out = _readouts(
                    zz.mean(axis=0), tag, grid, n_levels, nulls, cfg.topology.perm_null_orders, rng
                )
                d = rec.setdefault(
                    (tag, "static", k), {"hit": [], "base": [], "d_auc": [], "d_max": []}
                )
                d["hit"].append(float(out["bars"]) > 0)
                d["base"].append(float(base_static["bars"]) > 0)
                d["d_auc"].append(float(out["auc"]) - float(base_static["auc"]))
                d["d_max"].append(float(out["maxpers"]) - float(base_static["maxpers"]))
    sd_between: dict = {}
    for tag in CANDIDATE_RANKINGS:
        for agg in ("win", "static"):
            for r in ("auc", "maxpers"):
                v = np.array(
                    [
                        float(np.asarray(p.topology.get(f"cand_{tag}_own_{agg}_{r}", np.nan)))
                        for p in pats
                    ]
                )
                v = v[np.isfinite(v)]
                sd_between[(tag, agg, r)] = float(v.std(ddof=1)) if v.size > 2 else float("nan")
    out_c: dict = {}
    for (tag, agg, k), d in sorted(rec.items()):
        entry = out_c.setdefault(f"{tag}_own_{agg}", {"strengths_sd": {}})
        sa, sm = sd_between[(tag, agg, "auc")], sd_between[(tag, agg, "maxpers")]
        entry["strengths_sd"][f"{k:g}"] = {
            "detection": rate(np.array(d["hit"])),
            "unplanted": rate(np.array(d["base"])),
            "area_shift_in_between_sd": mean_se(np.array(d["d_auc"]) / sa)
            if sa > 0
            else mean_se(np.array([])),
            "longest_bar_shift_in_between_sd": mean_se(np.array(d["d_max"]) / sm)
            if sm > 0
            else mean_se(np.array([])),
        }
    return {"n_patients": len(pats), "ring_size": 4, "strengths_sd": strengths, "candidates": out_c}
