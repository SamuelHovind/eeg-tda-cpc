"""Stage 4 entry point (per patient), pipeline v2: within-window graph topology.

Input contract (written by Stage 3, `Paths.connectivity(pid)`, .npz):
    z_{band}          (n_windows, 171) debiased wPLI^2 edge vectors, one row per 60 s window
    z_{band}_halves   (n_windows, 2, 171) optional: the same from the first / second half of the
                      used sub-epochs (no shared samples)
    usable_{band}     (n_windows,) bool optional: window had at least K clean sub-epochs
    window_id         (n_windows,) int optional
for every band in `connectivity.bands_hz`. The primary band is decision `band`; the other band's
outputs carry the variant suffix `_altband` (Stage 9 contract).

Stage 3 also writes `surrogates_{primary band}` (n_windows, n_surrogates, 171), the surrogate
edge vectors for the surrogate null; `run` refuses a Stage 3 file without it (rerun Stage 3).

Output (`Paths.topology(pid)`, .npz): curves `{betti|landscape}_h{0|1}_{norm|raw}[_variant]`
(variants: excess, static, static_excess, and `_altband` versions), `scalar_*`, `window_*`,
`noise_var_*` (with halves), `n_windows`, `selected_window_id`, `static_window_id`,
`edge_ranking`, `residual_terms`.

Windows (2026-12-14): `selected_window_id` = all usable windows of the band (up to
topology.max_windows: beyond it, the fixed subset plus a seeded random choice of the rest), used for
every per-window and window-mean readout; `static_window_id` = the fixed seeded subset of
analysis_minutes x 60 / window_length_s windows (as before), used for the patient-mean (static)
candidates, so every patient's mean vector carries the same estimation noise. Stage 6 measures the
classical comparators on `selected_window_id`. These use decisions `edge_ranking` and `residual_terms` (rank filtration and its
null; residual_perm builds each window's own shuffle null). Plus, for the primary band, every
candidate ranking x null x aggregation x readout (`cand_*`, topology/candidates.py), so the pilot
can compare them without rerunning; Stage 9 takes its primary readout from them. A patient with fewer than
analysis_minutes x 60 / window_length_s usable windows in the primary band gets no topology file, only
`<file>.excluded.json` with counts; Stage 9 then counts it as "without topology" (analysis_minutes is
therefore also the inclusion minimum).
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.topology import delay, one_electrode
from eegtda.topology.candidates import fixed_nulls, patient_candidates
from eegtda.topology.graph_topology import (
    EDGE_RANKINGS,
    RESIDUAL_TERMS,
    RankNull,
    patient_graph_topology,
    rank_null,
    select_windows,
)
from eegtda.topology.landscapes import make_grid
from eegtda.topology.m1 import VERSION as M1_VERSION
from eegtda.topology.m1 import patient_readouts
from eegtda.utils.logging import get_logger
from eegtda.utils.seeds import make_rng
from eegtda.windows.windowing import windows_for_minutes

log = get_logger("topology.stage")


@lru_cache(maxsize=16)
def _null(
    n: int,
    grid: tuple[float, ...],
    n_levels: int,
    n_orders: int,
    seed: int,
    ranking: str = "raw",
    distance: bool = False,
) -> RankNull:
    """Null of one ranking (n_orders = random orders, or shuffles per window for residual_perm)."""
    return rank_null(
        n, np.array(grid), n_levels, n_orders=n_orders, seed=seed, ranking=ranking, distance=distance
    )


@lru_cache(maxsize=4)
def _fixed_nulls(n: int, grid: tuple[float, ...], n_levels: int, n_orders: int, seed: int) -> dict:
    return fixed_nulls(n, np.array(grid), n_levels, n_orders, seed)


def edge_ranking(cfg: Config) -> str:
    ranking = str(cfg.decisions.get("edge_ranking"))
    if ranking not in EDGE_RANKINGS:
        raise ValueError(f"edge_ranking {ranking!r} not in {EDGE_RANKINGS}")
    return ranking


def residual_distance(cfg: Config) -> bool:
    terms = str(cfg.decisions.get("residual_terms"))
    if terms not in RESIDUAL_TERMS:
        raise ValueError(f"residual_terms {terms!r} not in {RESIDUAL_TERMS}")
    return terms == "node_distance"


def decision_null(cfg: Config, n: int, grid: np.ndarray, n_levels: int) -> RankNull:
    """The null of the decided ranking (Stage 4 unsuffixed readouts and Stage 5)."""
    ranking = edge_ranking(cfg)
    orders = cfg.topology.perm_null_orders if ranking == "residual_perm" else cfg.topology.rank_null_orders
    return _null(n, tuple(grid), n_levels, orders, cfg.project.seed, ranking, residual_distance(cfg))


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
        "distance": residual_distance(cfg),
    }


def all_windows(avail: np.ndarray, fixed: np.ndarray, cap: int | None,
                rng: np.random.Generator) -> np.ndarray:  # fmt: skip
    """Sorted window indices for the window-mean readouts: every available window, or with more
    than `cap` the fixed subset plus a random choice of the others up to `cap`."""
    avail = np.asarray(avail, dtype=int)
    if cap is None or avail.size <= int(cap):
        return avail
    rest = np.setdiff1d(avail, fixed)
    extra = rng.choice(rest, size=max(int(cap) - fixed.size, 0), replace=False)
    return np.sort(np.concatenate([fixed, extra]))


def topology_for_patient(
    cfg: Config, patient_id: str, conn: dict[str, np.ndarray], earlier: dict[str, np.ndarray] | None = None
) -> dict[str, np.ndarray] | dict:
    """Readouts for one patient from Stage 3 arrays; returns {'excluded': {...}} if too few windows."""
    s = settings(cfg)
    # `earlier`: readouts of an earlier run on the same Stage 3 output. A part is kept only if it was
    # made by the same version of its calculation with the same settings (`*_stamp`)
    seed, d, old = cfg.project.seed, cfg.delay, earlier or {}

    def part(prefix: str, stamp: str, make) -> dict:
        if str(old.get(f"{prefix}stamp", "")) == stamp:
            return {k: v for k, v in old.items() if k.startswith(prefix)}
        res = make()
        return {**res, f"{prefix}stamp": np.array(stamp)} if res else {}

    one = (d.dim, d.one_electrode_points, d.one_electrode_segments, d.one_electrode_surrogates, d.min_segments)
    all19 = (d.dim, d.n_points, d.quantile, d.min_segments)
    m1 = part("m1_", f"{M1_VERSION}, seed {seed}", lambda: patient_readouts(conn, make_rng(seed, "stage4", patient_id, "m1")))
    m1.update(part("e1_", f"{one_electrode.VERSION}, seed {seed}, {one}", lambda: one_electrode.patient_readouts(
        conn, make_rng(seed, "stage4", patient_id, "one_electrode"), *one)))  # fmt: skip
    m1.update(part("dl_", f"{delay.VERSION}, {all19}", lambda: delay.patient_readouts(conn, *all19)))
    m1.update(delay.betti0(conn, d.dim, d.n_points, d.min_segments))
    if not cfg.topology.legacy_candidates:
        if not m1:
            return {"excluded": {"pooled_network": 0, "required_windows": s["n_windows"]}}
        m1["n_windows"] = np.array(len(conn.get("pn_window_id", [])))
        return m1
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
        rng = make_rng(cfg.project.seed, "stage4", patient_id, band)
        pick = select_windows(avail.size, s["n_windows"], rng)
        if pick is None:
            if band == s["band"]:
                return {"excluded": {"usable_windows": int(avail.size), "required": s["n_windows"]}}
            log.info("Stage 4 %s: secondary band %s has too few windows; skipped", patient_id, band)
            continue
        fixed = avail[pick]
        idx = all_windows(avail, fixed, cfg.topology.max_windows, rng)
        static_pos = np.searchsorted(idx, fixed)
        halves = conn.get(f"z_{band}_halves")
        n = int(round((1 + np.sqrt(1 + 8 * z.shape[1])) / 2))
        half_sel = None if halves is None else np.asarray(halves, dtype=float)[idx]
        res = patient_graph_topology(
            z[idx], s["grid"], s["n_levels"], decision_null(cfg, n, s["grid"], s["n_levels"]),
            s["pl_pairs"], halves=half_sel,
        )  # fmt: skip
        if band == s["band"]:
            surr = conn.get(f"surrogates_{band}")
            res.update(
                patient_candidates(
                    z[idx], s["grid"], s["n_levels"],
                    _fixed_nulls(n, tuple(s["grid"]), s["n_levels"], cfg.topology.rank_null_orders, cfg.project.seed),
                    make_rng(cfg.project.seed, "stage4", patient_id, "candidates"),
                    cfg.topology.perm_null_orders,
                    halves=half_sel,
                    surrogates=None if surr is None else np.asarray(surr, dtype=float)[idx],
                    n_static_draws=cfg.topology.static_surrogate_draws,
                    static_index=static_pos,
                    max_pooled=cfg.topology.surrogate_null_vectors,
                )
            )  # fmt: skip
        wids = np.asarray(conn.get("window_id", np.arange(len(z))))
        res["selected_window_id"] = wids[idx]
        res["static_window_id"] = wids[fixed]
        suffix = "" if band == s["band"] else "_altband"
        out.update({k + suffix: v for k, v in res.items()})
    out.update(m1)
    out["edge_ranking"] = np.array(s["edge_ranking"])
    out["residual_terms"] = np.array("node_distance" if s["distance"] else "node")
    return out


def run(cfg: Config, patient_id: str | None = None) -> None:
    assert patient_id is not None, "per-patient stage"
    paths = Paths.from_config(cfg)
    src = paths.connectivity(patient_id)
    if not src.exists():
        raise FileNotFoundError(f"Stage 3 output missing for {patient_id}: {src}")
    with np.load(src) as npz:
        conn = {k: npz[k] for k in npz.files}
    band = str(cfg.decisions.get("band"))
    if cfg.topology.legacy_candidates and cfg.connectivity.n_surrogates > 0 and f"surrogates_{band}" not in conn:
        raise ValueError(
            f"{patient_id}: Stage 3 output has no surrogates_{band} (made before 2026-11-27); "
            "rerun Stage 3"
        )
    dst = paths.topology(patient_id)
    old = None
    if not cfg.topology.legacy_candidates and dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        with np.load(dst) as npz:
            old = {k: npz[k] for k in npz.files if k.startswith(("m1_", "e1_", "dl_"))}
    res = topology_for_patient(cfg, patient_id, conn, old)
    dst.parent.mkdir(parents=True, exist_ok=True)
    marker = dst.with_suffix(".excluded.json")
    if "excluded" in res:
        dst.unlink(missing_ok=True)
        marker.write_text(json.dumps(res["excluded"]), encoding="utf-8")
        log.info("Stage 4 %s: excluded (%s)", patient_id, res["excluded"])
        return
    marker.unlink(missing_ok=True)
    np.savez_compressed(dst, **res)
    log.info("Stage 4 %s: %d windows -> %s", patient_id, int(res["n_windows"]), dst)
