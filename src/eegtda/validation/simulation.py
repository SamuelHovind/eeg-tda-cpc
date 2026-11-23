"""Simulated multichannel EEG with KNOWN state-switching structure, to check that the pipeline
(Stages 1-9) separates it from spectrum-preserving surrogates and recovers planted differences."""

from __future__ import annotations

import numpy as np

from eegtda.config import Config


def simulate_state_switching(
    cfg: Config, rng: np.random.Generator, n_states: int, mean_dwell_s: float, duration_h: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return (eeg: (n_channels, n_samples), state_sequence). Planted differences should include
    repertoire size, dwell time, ordered vs random transitions, and estimator-noise level."""
    raise NotImplementedError("Stage 10")
