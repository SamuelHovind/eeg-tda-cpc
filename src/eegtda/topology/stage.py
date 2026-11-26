"""Stage 7 entry point (per patient), pipeline v2: within-window graph topology.

Input contract (written by Stage 3, `Paths.connectivity(pid)`, .npz):
    z_{band}          (n_windows, 171) debiased wPLI^2 edge vectors, one row per 60 s window
    z_{band}_halves   (n_windows, 2, 171) optional: the same from odd / even sub-epochs
    usable_{band}     (n_windows,) bool optional: window had at least K clean sub-epochs
    window_id         (n_windows,) int optional
for every band in `connectivity.bands_hz`. The primary band is decision `band`; the other band's
outputs carry the variant suffix `_altband` (Stage 11 contract).

Output (`Paths.topology(pid)`, .npz): curves `{betti|landscape}_h{0|1}_{norm|raw}[_variant]`
(variants: excess, static, static_excess, and `_altband` versions), `scalar_*`, `window_*`,
`noise_var_*` (with halves), `n_windows`, `selected_window_id`, `edge_ranking`. The rank
filtration uses decision `edge_ranking`; the other ranking's H1 readouts are stored too, suffixed
`_rawrank` or `_noderes` (Betti-1 curve and excess, auc_excess_h1, max_pers_h1,
n_bars_above_null), with the electrode-level diagnostics `node_r2` / `node_sd`, so the pilot can
compare the two without rerunning. A patient with fewer than
analysis_minutes x 60 / window_length_s usable windows in the primary band gets no topology file, only
`<file>.excluded.json` with counts; Stage 11 then counts it as "without topology".
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.topology.graph_topology import (
    EDGE_RANKINGS,
    RankNull,
    patient_graph_topology,
    rank_null,
    select_windows,
)
from eegtda.topology.landscapes import make_grid
from eegtda.utils.logging import get_logger
from eegtda.utils.seeds import make_rng
from eegtda.windows.windowing import windows_for_minutes

log = get_logger("topology.stage")


@lru_cache(maxsize=8)
def _null(
    n: int, grid: tuple[float, ...], n_levels: int, n_orders: int, seed: int, ranking: str = "raw"
) -> RankNull:
    return rank_null(n, np.array(grid), n_levels, n_orders=n_orders, seed=seed, ranking=ranking)


def edge_ranking(cfg: Config) -> str:
    ranking = str(cfg.decisions.get("edge_ranking"))
    if ranking not in EDGE_RANKINGS:
        raise ValueError(f"edge_ranking {ranking!r} not in {EDGE_RANKINGS}")
    return ranking


def settings(cfg: Config) -> dict:
    pairs = cfg.decisions.get("persistent_laplacian_pairs") or []
    pairs = tuple((float(a), float(b)) for a, b in pairs)
    for a, b in pairs:
        if not 0 < a <= b <= 1:
            raise ValueError(f"persistent_laplacian_pairs: bad pair {(a, b)}")
    return {
        "band": str(cfg.decisions.get("band")),
        "grid": make_grid(cfg.decisions.get("landscape_grid")),
        "n_levels": int(cfg.decisions.get("landscape_n_levels")),
        "n_windows": windows_for_minutes(cfg, float(cfg.decisions.get("window_length_s"))),
        "pl_pairs": pairs,
        "edge_ranking": edge_ranking(cfg),
    }


def topology_for_patient(
    cfg: Config, patient_id: str, conn: dict[str, np.ndarray]
) -> dict[str, np.ndarray] | dict:
    """Readouts for one patient from Stage 3 arrays; returns {'excluded': {...}} if too few windows."""
    s = settings(cfg)
    bands = list(cfg.connectivity.bands_hz)
    if s["band"] not in bands:
        raise ValueError(f"primary band {s['band']!r} not in connectivity.bands_hz {bands}")
    out: dict[str, np.ndarray] = {}
    for band in [s["band"]] + [b for b in bands if b != s["band"]]:
        key = f"z_{band}"
        if key not in conn:
            if band == s["band"]:
                raise KeyError(f"Stage 3 output has no {key}")
            continue
        z = np.asarray(conn[key], dtype=float)
        usable = np.asarray(conn.get(f"usable_{band}", np.ones(len(z), dtype=bool)), dtype=bool)
        avail = np.flatnonzero(usable)
        rng = make_rng(cfg.project.seed, "stage7", patient_id, band)
        pick = select_windows(avail.size, s["n_windows"], rng)
        if pick is None:
            if band == s["band"]:
                return {"excluded": {"usable_windows": int(avail.size), "required": s["n_windows"]}}
            log.info("Stage 7 %s: secondary band %s has too few windows; skipped", patient_id, band)
            continue
        idx = avail[pick]
        halves = conn.get(f"z_{band}_halves")
        n = int(round((1 + np.sqrt(1 + 8 * z.shape[1])) / 2))
        nulls = {
            r: _null(n, tuple(s["grid"]), s["n_levels"], cfg.topology.rank_null_orders, cfg.project.seed, r)
            for r in EDGE_RANKINGS
        }  # fmt: skip
        other = next(r for r in EDGE_RANKINGS if r != s["edge_ranking"])
        res = patient_graph_topology(
            z[idx], s["grid"], s["n_levels"], nulls[s["edge_ranking"]], s["pl_pairs"],
            halves=None if halves is None else np.asarray(halves, dtype=float)[idx],
            check_null=nulls[other],
        )  # fmt: skip
        wid = np.asarray(conn.get("window_id", np.arange(len(z))))[idx]
        res["selected_window_id"] = wid
        suffix = "" if band == s["band"] else "_altband"
        out.update({k + suffix: v for k, v in res.items()})
    out["edge_ranking"] = np.array(s["edge_ranking"])
    return out


def run(cfg: Config, patient_id: str | None = None) -> None:
    assert patient_id is not None, "per-patient stage"
    paths = Paths.from_config(cfg)
    src = paths.connectivity(patient_id)
    if not src.exists():
        raise FileNotFoundError(f"Stage 3 output missing for {patient_id}: {src}")
    with np.load(src) as npz:
        conn = {k: npz[k] for k in npz.files}
    res = topology_for_patient(cfg, patient_id, conn)
    dst = paths.topology(patient_id)
    dst.parent.mkdir(parents=True, exist_ok=True)
    marker = dst.with_suffix(".excluded.json")
    if "excluded" in res:
        dst.unlink(missing_ok=True)
        marker.write_text(json.dumps(res["excluded"]), encoding="utf-8")
        log.info("Stage 7 %s: excluded (%s)", patient_id, res["excluded"])
        return
    marker.unlink(missing_ok=True)
    np.savez_compressed(dst, **res)
    log.info("Stage 7 %s: %d windows -> %s", patient_id, int(res["n_windows"]), dst)
