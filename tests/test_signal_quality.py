"""Changes after the independent critique (2026-12-14): first/second halves, shared-sign
surrogates, edge-profile reliability, reliability-capped readouts, spline adjusters, tie-break."""

import numpy as np
import pytest

from eegtda.connectivity.dwpli import dwpli_from_spectra, split_halves
from eegtda.connectivity.surrogate_null import block_for, min_gap_for, signflip_null
from eegtda.stats.splines import rcs_basis, rcs_knots
from eegtda.topology import matching
from eegtda.topology.candidates import fixed_nulls, patient_candidates
from eegtda.topology.graph_topology import _tie_order, edge_filtration

GRID = np.linspace(0, 1, 101)


def _spectra(rng, k=30, c=6, f=5):
    return rng.normal(size=(k, c, f)) + 1j * rng.normal(size=(k, c, f))


def test_split_halves_share_no_samples():
    pos = np.arange(59)
    a, b = split_halves(pos, min_gap_for(0.5))
    assert a.size == b.size == 29
    assert pos[b].min() - pos[a].max() >= min_gap_for(0.5)
    a, b = split_halves(np.array([0, 1, 2, 3, 4, 5]), 2)  # boundary pair too close: one dropped
    assert a.size == b.size and np.arange(6)[b].min() - np.arange(6)[a].max() >= 2
    with pytest.raises(ValueError):
        split_halves(np.array([0]), 2)


def test_block_length_in_seconds():
    assert block_for(12.0, 2.0, 0.5) == 12
    assert block_for(1.0, 2.0, 0.5) == 4  # never shorter than 2 x the overlap span
    assert block_for(12.0, 2.0, 0.0) == 6


def test_shared_signs_equal_time_reversing_whole_sub_epochs():
    """One sign for every pair = conjugating the flipped sub-epochs' spectra (time reversal)."""
    rng = np.random.default_rng(3)
    spec = _spectra(rng)
    iu = np.triu_indices(spec.shape[1], 1)
    out = signflip_null(spec, 1, np.random.default_rng(0), block=1, shared=True)[0]
    r = np.random.default_rng(0)
    r.integers(1)  # the block offset drawn first
    signs = r.choice((-1.0, 1.0), size=(spec.shape[0], 1))
    flipped = np.where(signs[:, :, None] < 0, np.conj(spec), spec)
    assert out == pytest.approx(dwpli_from_spectra(flipped)[iu], abs=1e-10)


def test_edge_profile_reliability():
    rng = np.random.default_rng(1)
    signal = rng.normal(size=171)
    same = np.stack([np.stack([signal, signal])] * 4)  # (W, 2, E)
    assert matching.edge_profile_reliability(same) == pytest.approx(1.0)
    noise = rng.normal(size=(4, 2, 171))
    assert matching.edge_profile_reliability(noise) < 0.4
    assert np.isnan(matching.edge_profile_reliability(np.full((2, 2, 171), np.nan)))


def _patient(rng, signal_sd, w=4):
    base = rng.normal(0, signal_sd, 171)
    z = base + rng.normal(0, 0.02, (w, 171))
    halves = np.stack([base + rng.normal(0, 0.028, (w, 171)) for _ in range(2)], axis=1)
    return z, halves


def test_single_candidate_matches_patient_candidates_for_fixed_nulls():
    rng = np.random.default_rng(2)
    z, _ = _patient(rng, 0.05)
    nulls = fixed_nulls(19, GRID, 3, 200, 7)
    allc = patient_candidates(z, GRID, 3, nulls, np.random.default_rng(0), 5)
    for key in ("cand_noderes_own_win_auc", "cand_raw_own_static_bars", "cand_noderes_dist_own_win_maxpers"):
        got = matching.single_candidate(z, key, GRID, 3, nulls, np.random.default_rng(0), 5)
        assert got == pytest.approx(float(allc[key]))


def test_capped_readout_adds_noise_only_above_the_target():
    rng = np.random.default_rng(4)
    nulls = fixed_nulls(19, GRID, 3, 200, 7)
    key = "cand_noderes_own_static_auc"
    z, h = _patient(rng, 0.2)  # very reliable
    res = matching.capped_readout(z, h, key, 0.6, GRID, 3, nulls, np.random.default_rng(0), draws=3)
    assert res["capped"] == 1.0 and res["added_variance"] > 0 and res["reliability"] > 0.6
    # the added variance brings the patient-mean vector's reliability to the target
    v = z.mean(axis=0).var()
    assert res["reliability"] * v / (v + res["added_variance"]) == pytest.approx(0.6)
    z2, h2 = _patient(rng, 0.005)  # unreliable: left as it is
    res2 = matching.capped_readout(z2, h2, key, 0.6, GRID, 3, nulls, np.random.default_rng(0))
    assert res2["capped"] == 0.0 and res2["added_variance"] == 0.0
    assert res2["value"] == pytest.approx(
        matching.single_candidate(z2, key, GRID, 3, nulls, np.random.default_rng(0), 20)
    )
    with pytest.raises(ValueError):
        matching.capped_readout(z, h, key, 1.0, GRID, 3, nulls, rng)


def test_parse_key():
    assert matching.parse_key("cand_noderes_dist_surr_win_auc") == ("noderes_dist", "surr", "win", "auc")
    with pytest.raises(ValueError):
        matching.parse_key("cand_nothing_own_win_auc")


def test_restricted_cubic_spline_is_linear_beyond_the_outer_knots():
    x = np.linspace(0, 10, 201)
    knots = rcs_knots(x, 4)
    b = rcs_basis(x, knots)
    assert b.shape == (201, 3) and np.allclose(b[:, 0], x)
    tail = x > knots[-1]
    for j in range(1, 3):
        assert np.allclose(np.diff(b[tail, j], 2), 0.0, atol=1e-9)  # linear: no curvature
        assert np.allclose(b[x < knots[0], j], 0.0)
    assert rcs_basis(x, knots, include_linear=False).shape == (201, 2)
    assert rcs_basis(x, np.array([1.0]), include_linear=False).shape == (201, 0)


def test_ties_are_broken_by_a_fixed_random_order_not_by_index():
    f = edge_filtration(np.zeros(171), "norm")
    order = np.argsort(f)
    assert (order == np.argsort(_tie_order(171))).all() and not (order == np.arange(171)).all()
    z = np.r_[np.ones(10), np.zeros(161)]  # untied edges keep their place
    assert set(np.argsort(edge_filtration(z, "norm"))[:10]) == set(range(10))


def test_all_windows_keep_the_fixed_subset_and_respect_the_cap():
    from eegtda.topology.stage import all_windows

    avail = np.arange(10, 110)
    fixed = np.array([12, 40, 77, 90])
    assert (all_windows(avail, fixed, None, np.random.default_rng(0)) == avail).all()
    assert (all_windows(avail, fixed, 200, np.random.default_rng(0)) == avail).all()
    capped = all_windows(avail, fixed, 20, np.random.default_rng(0))
    assert capped.size == 20 and set(fixed) <= set(capped) and (np.diff(capped) > 0).all()


def test_static_candidates_use_only_the_static_rows():
    rng = np.random.default_rng(6)
    z = rng.normal(0, 0.05, (10, 171))
    nulls = fixed_nulls(19, GRID, 3, 200, 7)
    si = np.array([1, 4, 6, 8])
    out = patient_candidates(z, GRID, 3, nulls, np.random.default_rng(0), 5, static_index=si)
    only = patient_candidates(z[si], GRID, 3, nulls, np.random.default_rng(0), 5)
    assert float(out["cand_noderes_own_static_auc"]) == pytest.approx(float(only["cand_noderes_own_static_auc"]))
    assert out["cand_noderes_own_win_auc_windows"].size == 10  # window mean over all rows
    with pytest.raises(ValueError):
        patient_candidates(z, GRID, 3, nulls, rng, 5, static_index=np.array([12]))
