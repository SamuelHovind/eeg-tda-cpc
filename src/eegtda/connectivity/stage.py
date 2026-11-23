"""Stage 3 entry point (per patient)."""

from __future__ import annotations

from eegtda.config import Config
from eegtda.paths import Paths


def run(cfg: Config, patient_id: str | None = None) -> None:
    assert patient_id is not None, "per-patient stage"
    paths = Paths.from_config(cfg)
    # 1. load the patient's harmonized recordings + Paths.windows(patient_id); keep is_valid windows only
    # 2. per valid window: dwpli.dwpli_matrix(window, sfreq, dwpli.band_for(cfg), dwpli.design_for(cfg))
    #    -> vectorize.matrix_to_edges. Keep K FIXED: drop whole windows, never single sub-epochs
    #    (the finite-K bias under coupling depends on K; see docs/dwpli_subepochs.md)
    # 3. window_benchmarks.window_benchmarks(...) -> append columns to the window table
    # 4. save Paths.connectivity(patient_id): Z (n_windows, 171) + window_id; rewrite Paths.windows(...)
    raise NotImplementedError(f"Stage 3 for {patient_id}; output -> {paths.connectivity(patient_id)}")
