"""Stage 8 entry point (per patient)."""

from __future__ import annotations

from eegtda.config import Config
from eegtda.paths import Paths


def run(cfg: Config, patient_id: str | None = None) -> None:
    assert patient_id is not None, "per-patient stage"
    paths = Paths.from_config(cfg)
    # 1. load Z (Paths.connectivity) and window table; runs = windowing.contiguous_runs(table)
    # 2. radius = recurrence.recurrence_radius(Z, decisions['recurrence_quantile'])
    # 3. R_i(lag) at decisions['recurrence_lags_min'] (minutes -> windows via window_length_s)
    # 4. scalar = recurrence.summarize_recurrence(...); leave_and_return as secondary
    # 5. comparators: autocorrelation_at_lags, autocorrelation_time, step_sizes, time_shuffle_check
    # 6. save Paths.temporal(patient_id)
    raise NotImplementedError(f"Stage 8 for {patient_id}; output -> {paths.temporal(patient_id)}")
