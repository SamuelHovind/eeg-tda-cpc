"""Stage 8 entry point (per patient), pipeline v2: window-to-window variability.

Uses the variability-scale arrays of Stage 3 (`z_{band}_var`, `z_{band}_var_halves`,
`usable_{band}_var`, `window_id_var`; primary band), whose windows Stage 2 cut at
`variability_window_s`. Exactly analysis_minutes x 60 / variability_window_s usable windows are
taken (seeded random subset, independent of Stage 7's choice); a patient with fewer gets no row,
only `<file>.excluded.json` with counts. Readouts and the noise correction: temporal/variability.py.

Output `Paths.temporal(pid)` (.parquet), one row: patient_id, n_windows, window_s, and per readout
(auc_excess_h1, log_path_length) `sd_`, `sd_raw_`, `noise_var_`. The v1 recurrence and
autocorrelation stubs (temporal/recurrence.py, temporal/autocorrelation.py) are retired.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.temporal.variability import patient_variability
from eegtda.topology.graph_topology import select_windows
from eegtda.topology.landscapes import make_grid
from eegtda.topology.stage import _null, edge_ranking
from eegtda.utils.logging import get_logger
from eegtda.utils.seeds import make_rng
from eegtda.windows.windowing import windows_for_minutes

log = get_logger("temporal.stage")


def variability_for_patient(cfg: Config, patient_id: str) -> pd.DataFrame | dict:
    paths = Paths.from_config(cfg)
    src = paths.connectivity(patient_id)
    if not src.exists():
        raise FileNotFoundError(f"Stage 3 output missing for {patient_id}: {src}")
    band = str(cfg.decisions.get("band"))
    window_s = float(cfg.decisions.get("variability_window_s"))
    table = pd.read_parquet(paths.windows(patient_id))
    var_rows = table[table["scale"] == "variability"]
    lengths = (var_rows["stop_s"] - var_rows["start_s"]).round(6).unique()
    if len(var_rows) and (len(lengths) != 1 or abs(float(lengths[0]) - window_s) > 1e-6):
        raise ValueError(
            f"{patient_id}: variability windows are {sorted(lengths)} s but variability_window_s is "
            f"{window_s:g}; rerun Stages 2 and 3"
        )
    n_needed = windows_for_minutes(cfg, window_s)
    with np.load(src) as npz:
        usable = np.asarray(npz[f"usable_{band}_var"], dtype=bool)
        z_all, h_all, ids = npz[f"z_{band}_var"], npz[f"z_{band}_var_halves"], npz["window_id_var"]
    avail = np.flatnonzero(usable)
    pick = select_windows(avail.size, n_needed, make_rng(cfg.project.seed, "stage8", patient_id))
    if pick is None:
        return {"excluded": {"usable_windows": int(avail.size), "required": n_needed}}
    idx = avail[pick]
    grid = make_grid(cfg.decisions.get("landscape_grid"))
    n_levels = int(cfg.decisions.get("landscape_n_levels"))
    n_ch = int(round((1 + np.sqrt(1 + 8 * z_all.shape[1])) / 2))
    null = _null(
        n_ch,
        tuple(grid),
        n_levels,
        cfg.topology.rank_null_orders,
        cfg.project.seed,
        edge_ranking(cfg),
    )
    res = patient_variability(z_all[idx], h_all[idx], grid, n_levels, null)
    row: dict[str, object] = {
        "patient_id": patient_id,
        "n_windows": int(idx.size),
        "window_s": window_s,
    }
    row.update(res)
    log.debug("Stage 8 %s: windows %s", patient_id, ids[idx].tolist())
    return pd.DataFrame([row])


def run(cfg: Config, patient_id: str | None = None) -> None:
    assert patient_id is not None, "per-patient stage"
    out = Paths.from_config(cfg).temporal(patient_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    marker = out.with_suffix(".excluded.json")
    res = variability_for_patient(cfg, patient_id)
    if isinstance(res, dict):
        out.unlink(missing_ok=True)
        marker.write_text(json.dumps(res["excluded"]), encoding="utf-8")
        log.info("Stage 8 %s: excluded (%s)", patient_id, res["excluded"])
        return
    marker.unlink(missing_ok=True)
    res.to_parquet(out, index=False)
    log.info(
        "Stage 8 %s: %d window(s) of %g s -> %s",
        patient_id,
        int(res["n_windows"].iloc[0]),
        float(res["window_s"].iloc[0]),
        out,
    )
