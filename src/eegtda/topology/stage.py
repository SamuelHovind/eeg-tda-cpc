"""Stage 4 (per patient): the loops of the coupling network (topology/m1.py, `m1_`) and of the signal
(one electrode at a time: one_electrode.py, `e1_`; all electrodes in one cloud: delay.py, `dl_`).
Output `Paths.topology(pid)` (.npz); no file for a patient without enough usable minutes."""

from __future__ import annotations

import numpy as np

from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.topology import delay, m1, one_electrode
from eegtda.utils.files import save_npz
from eegtda.utils.seeds import make_rng


def topology_for_patient(cfg: Config, patient_id: str, conn: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    seed, d = cfg.project.seed, cfg.delay
    return {
        **m1.patient_readouts(conn, make_rng(seed, "stage4", patient_id, "m1")),
        **one_electrode.patient_readouts(conn, make_rng(seed, "stage4", patient_id, "one_electrode"), d.dim,
                                         d.one_electrode_points, d.one_electrode_segments,
                                         d.one_electrode_surrogates, d.min_segments),
        **one_electrode.long_readouts(conn, make_rng(seed, "signal10", patient_id), d.dim, d.one_electrode_points,
                                      d.one_electrode_segments, d.one_electrode_surrogates),
        **delay.patient_readouts(conn, d.dim, d.n_points, d.quantile, d.min_segments),
        **delay.betti0(conn, d.dim, d.n_points, d.min_segments),
    }  # fmt: skip


def run(cfg: Config, patient_id: str | None = None) -> None:
    assert patient_id is not None, "per-patient stage"
    paths = Paths.from_config(cfg)
    with np.load(paths.connectivity(patient_id)) as npz:
        conn = {k: npz[k] for k in npz.files}
    if not conn:
        return
    save_npz(paths.topology(patient_id), topology_for_patient(cfg, patient_id, conn))
