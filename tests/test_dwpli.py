"""dwPLI estimator: null unbiasedness, overlap noise reduction, volume-conduction rejection, K handling.

The simulation designs mirror the pilot's question (30 s windows, 4-13 Hz, 200 Hz, independent pink
noise) with few repetitions so the suite stays fast; thresholds leave room for Monte Carlo error.
"""

from __future__ import annotations

import numpy as np
import pytest

from eegtda.config import Config
from eegtda.connectivity.dwpli import (
    SubEpochDesign,
    band_for,
    design_for,
    dwpli_matrix,
    segment_starts,
    select_segments,
)

FS = 200.0
BAND = (4.0, 13.0)


def pink(rng: np.random.Generator, n_ch: int, n: int) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal((n_ch, n)), axis=-1)
    f = np.fft.rfftfreq(n, 1 / FS)
    f[0] = f[1]
    return np.fft.irfft(spec / np.sqrt(f), n=n, axis=-1)


def null_values(design: SubEpochDesign, reps: int, seed: int, debias: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for r in range(reps):
        w = pink(rng, 2, int(30 * FS))
        out[r] = dwpli_matrix(w, FS, BAND, design, debias=debias)[0, 1]
    return out


def test_n_segments_matches_design_table():
    assert SubEpochDesign(2, 0.0).n_segments(30) == 15
    assert SubEpochDesign(2, 0.5).n_segments(30) == 29
    assert SubEpochDesign(2, 0.0).n_segments(60) == 30
    assert SubEpochDesign(1, 0.0).n_segments(30) == 30
    assert SubEpochDesign(4, 0.0).n_segments(30) == 7


def test_design_validation():
    with pytest.raises(ValueError):
        SubEpochDesign(0, 0.0)
    with pytest.raises(ValueError):
        SubEpochDesign(2, 1.0)
    with pytest.raises(ValueError):
        SubEpochDesign(2, -0.1)


def test_segments_actually_used_equal_nominal_k():
    n, n_seg = int(30 * FS), int(2 * FS)
    for design in (SubEpochDesign(2, 0.0), SubEpochDesign(2, 0.5)):
        starts = segment_starts(n, n_seg, design.overlap)
        assert len(starts) == design.n_segments(30)
        assert starts[-1] + n_seg <= n


def test_shape_symmetry_diagonal():
    w = pink(np.random.default_rng(0), 5, int(30 * FS))
    m = dwpli_matrix(w, FS, BAND, SubEpochDesign(2, 0.5))
    assert m.shape == (5, 5)
    np.testing.assert_allclose(m, m.T)
    assert np.all(np.diag(m) == 0)


def test_null_is_unbiased_and_plain_wpli_is_not():
    d = SubEpochDesign(2, 0.0)
    deb = null_values(d, 150, seed=1)
    plain = null_values(d, 150, seed=1, debias=False)
    se = deb.std(ddof=1) / np.sqrt(len(deb))
    assert abs(deb.mean()) < 4 * se
    assert plain.mean() > 0.08  # plain wPLI^2 at K=15 sits near 0.12 under the null
    assert deb.min() < 0  # can be negative: it is not clipped


def test_overlap_reduces_noise_like_a_longer_window():
    sd_none = null_values(SubEpochDesign(2, 0.0), 150, seed=2).std(ddof=1)
    sd_half = null_values(SubEpochDesign(2, 0.5), 150, seed=2).std(ddof=1)
    # simulation: 0.045 vs 0.027 (ratio 0.6, ~ sqrt(15/29) = 0.72 would be the independent-K bound)
    assert sd_half < 0.85 * sd_none
    # overlap must not introduce a null bias
    assert abs(null_values(SubEpochDesign(2, 0.5), 150, seed=3).mean()) < 0.015


def test_zero_lag_shared_signal_is_rejected():
    rng = np.random.default_rng(4)
    vals = []
    for _ in range(40):
        src = pink(rng, 1, int(30 * FS))[0]
        w = np.stack([src + 0.2 * pink(rng, 1, src.size)[0], src + 0.2 * pink(rng, 1, src.size)[0]])
        vals.append(dwpli_matrix(w, FS, BAND, SubEpochDesign(2, 0.5))[0, 1])
    assert abs(np.mean(vals)) < 0.05  # volume conduction: |coherence| high, wPLI ~ 0


def test_lagged_coupling_is_detected():
    rng = np.random.default_rng(5)
    lag = int(0.03 * FS)  # 30 ms: a consistent non-zero phase lag over the band
    vals = []
    for _ in range(40):
        src = pink(rng, 1, int(30 * FS) + lag)[0]
        w = np.stack(
            [
                src[lag:] + 0.3 * pink(rng, 1, src.size - lag)[0],
                src[:-lag] + 0.3 * pink(rng, 1, src.size - lag)[0],
            ]
        )
        vals.append(dwpli_matrix(w, FS, BAND, SubEpochDesign(2, 0.5))[0, 1])
    assert np.mean(vals) > 0.3


def test_finite_k_bias_under_coupling_is_smaller_with_more_segments():
    """Why K must be fixed per window: coupled estimates depend on K (about -0.8/K)."""
    rng = np.random.default_rng(6)
    lag = int(0.03 * FS)
    ref, short = [], []
    for _ in range(40):
        src = pink(rng, 1, int(120 * FS) + lag)[0]
        n = src.size - lag
        w = np.stack([src[lag:] + 0.3 * pink(rng, 1, n)[0], src[:-lag] + 0.3 * pink(rng, 1, n)[0]])
        ref.append(dwpli_matrix(w, FS, BAND, SubEpochDesign(2, 0.5))[0, 1])  # K = 119
        short.append(
            np.mean(
                [
                    dwpli_matrix(
                        w[:, i * 1200 : (i + 1) * 1200 + 0], FS, BAND, SubEpochDesign(2, 0.0)
                    )[0, 1]
                    for i in range(0, 20)
                ]
            )
        )
    # per-30s-window estimates (K=15) averaged over windows sit below the high-K estimate
    assert np.mean(short) < np.mean(ref)


def test_halves_first_second_are_disjoint_in_samples():
    n, n_seg = int(30 * FS), int(2 * FS)
    starts = segment_starts(n, n_seg, 0.5)
    first = select_segments(starts, n_seg, n, "first")
    second = select_segments(starts, n_seg, n, "second")
    assert len(first) > 0 and len(second) > 0
    last_first = starts[first].max() + n_seg
    first_second = starts[second].min()
    assert last_first <= first_second
    assert len(first) + len(second) < len(starts)  # straddling sub-epochs are dropped


def test_odd_even_partition_all():
    n, n_seg = int(30 * FS), int(2 * FS)
    starts = segment_starts(n, n_seg, 0.5)
    odd = select_segments(starts, n_seg, n, "odd")
    even = select_segments(starts, n_seg, n, "even")
    assert sorted([*odd, *even]) == list(range(len(starts)))


def test_unknown_half_and_short_window_raise():
    w = pink(np.random.default_rng(7), 2, int(30 * FS))
    with pytest.raises(ValueError):
        dwpli_matrix(w, FS, BAND, SubEpochDesign(2, 0.0), half="middle")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        dwpli_matrix(w[:, : int(3 * FS)], FS, BAND, SubEpochDesign(2, 0.0))  # a single sub-epoch


def test_design_and_band_from_config(cfg_pilot: Config):
    # proposal: 2 s / 50 % for theta-alpha (docs/simulations.md), 4 s / 50 % for delta (frequency resolution)
    assert design_for(cfg_pilot) == SubEpochDesign(2.0, 0.5)  # primary band
    assert design_for(cfg_pilot, "theta_alpha") == SubEpochDesign(2.0, 0.5)
    assert design_for(cfg_pilot, "delta") == SubEpochDesign(4.0, 0.5)
    with pytest.raises(KeyError):
        design_for(cfg_pilot, "gamma")
    assert band_for(cfg_pilot) == (4.0, 13.0)
    assert band_for(cfg_pilot, "secondary") == (1.0, 4.0)
    flat = [
        SubEpochDesign.from_decision(o)
        for o in cfg_pilot.decisions.options("sub_epoch_design")
        if "sub_epoch_s" in o
    ]
    assert SubEpochDesign(2.0, 0.5) in flat and SubEpochDesign(2.0, 0.0) in flat


def test_overlap_design_can_be_locked(cfg: Config):
    cfg.decisions.lock(
        "sub_epoch_design", {"sub_epoch_s": 2.0, "overlap": 0.5}, "split-half ratio best"
    )
    assert design_for(cfg) == SubEpochDesign(2.0, 0.5)
    assert design_for(cfg, "delta") == SubEpochDesign(2.0, 0.5)  # one design for every band
