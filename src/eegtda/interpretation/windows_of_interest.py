"""Identify the windows that drive group differences, and pair them with matched comparison windows.

Windows are described by their stored benchmark columns and background class (see
`driver_description`); nothing here involves a human reader.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist

from eegtda.config import Config
from eegtda.paths import Paths


def _load(cfg: Config, patient_id: str) -> tuple[np.ndarray, pd.DataFrame]:
    paths = Paths.from_config(cfg)
    with np.load(paths.connectivity(patient_id), allow_pickle=False) as npz:
        z, ids = np.asarray(npz["z"], dtype=float), np.asarray(npz["window_ids"])
    table = pd.read_parquet(paths.windows(patient_id)).set_index("window_id").loc[ids].reset_index()
    return z, table


def extreme_state_windows(cfg: Config, patient_id: str, top_k: int) -> pd.DataFrame:
    """Windows farthest from the patient's cloud centre (coordinate-wise median): candidate
    artifacts / regime changes. Rows come from the window table plus ``distance_from_centre``."""
    z, table = _load(cfg, patient_id)
    dist = np.linalg.norm(z - np.median(z, axis=0), axis=1)
    order = np.argsort(-dist)[:top_k]
    return table.iloc[order].assign(distance_from_centre=dist[order]).reset_index(drop=True)


def long_mst_edge_windows(z: np.ndarray, top_k: int) -> pd.DataFrame:
    """Window pairs joined by the longest MST edges (= the longest finite H0 bars): abrupt jumps,
    isolated artifact windows, or genuine regime changes? Columns: i, j (row indices into z),
    length, rank (1 = longest)."""
    z = np.asarray(z, dtype=float)
    mst = minimum_spanning_tree(cdist(z, z)).tocoo()
    order = np.argsort(-mst.data)[:top_k]
    return pd.DataFrame(
        {"i": mst.row[order], "j": mst.col[order], "length": mst.data[order], "rank": np.arange(1, len(order) + 1)}
    )


def representative_cycles(z: np.ndarray, top_k: int) -> list[np.ndarray]:
    """Window indices supporting the cocycle representatives of the top_k longest H1 bars (ripser
    ``do_cocycles``). A cocycle is a representative of the cohomology class, not a minimal cycle, so
    treat the support as the windows involved in the loop, not as an ordered path. Check timestamps:
    contiguous = a single excursion that returned; interleaved = recurrence."""
    from ripser import ripser

    res = ripser(np.asarray(z, dtype=float), maxdim=1, do_cocycles=True)
    dgm = res["dgms"][1]
    if len(dgm) == 0:
        return []
    order = np.argsort(-(dgm[:, 1] - dgm[:, 0]))[:top_k]
    out = []
    for k in order:
        cocycle = np.asarray(res["cocycles"][1][k])
        out.append(np.unique(cocycle[:, :2].astype(int)))
    return out


def matched_comparison_windows(
    selected: pd.DataFrame,
    pool: pd.DataFrame,
    rng: np.random.Generator,
    match_on: tuple[str, ...] = ("background_class", "clock_bin"),
) -> pd.DataFrame:
    """For each selected window, one window from `pool` (windows of OTHER outcome groups) with the
    same background class and recording-time bin, drawn without replacement. Selected windows with
    no available match are returned with ``matched = False`` rather than dropped."""
    pool = pool.copy()
    rows = []
    for _, w in selected.iterrows():
        cand = pool
        for col in match_on:
            cand = cand[cand[col] == w[col]]
        if len(cand) == 0:
            rows.append({"matched": False, **{c: w[c] for c in match_on}})
            continue
        pick = cand.iloc[int(rng.integers(len(cand)))]
        pool = pool.drop(index=pick.name)
        rows.append({"matched": True, **pick.to_dict()})
    return pd.DataFrame(rows)
