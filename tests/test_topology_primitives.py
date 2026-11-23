import numpy as np
import pytest

from eegtda.config import Config
from eegtda.topology.landscapes import betti_curve, make_grid, persistence_landscape
from eegtda.topology.normalize import median_pairwise_distance, scale_normalize
from eegtda.topology.persistence import patient_topology, rips_diagrams


def test_landscape_of_one_bar_is_a_tent():
    grid = np.linspace(0, 4, 9)  # 0, .5, ..., 4
    lam = persistence_landscape(np.array([[1.0, 3.0]]), grid, n_levels=2)
    assert lam.shape == (2, 9)
    expected = np.array([0, 0, 0, 0.5, 1.0, 0.5, 0, 0, 0])  # peak (d-b)/2 = 1 at t = 2
    np.testing.assert_allclose(lam[0], expected)
    assert np.all(lam[1] == 0)


def test_landscape_levels_are_ordered_and_second_level_sees_overlap():
    grid = np.linspace(0, 6, 61)
    dgm = np.array([[0.0, 4.0], [1.0, 5.0]])
    lam = persistence_landscape(dgm, grid, n_levels=3)
    assert np.all(lam[0] >= lam[1]) and np.all(lam[1] >= lam[2])
    assert lam[1].max() > 0 and np.all(lam[2] == 0)
    at = lambda t: int(np.argmin(np.abs(grid - t)))  # noqa: E731
    assert lam[0][at(2.0)] == pytest.approx(2.0)  # tent of [0, 4] peaks at 2
    assert lam[1][at(2.0)] == pytest.approx(1.0)  # tent of [1, 5] at t=2: min(2-1, 5-2)


def test_landscape_ignores_infinite_bars_and_handles_empty():
    grid = np.linspace(0, 1, 11)
    assert np.all(persistence_landscape(np.array([[0.0, np.inf]]), grid, 2) == 0)
    assert np.all(persistence_landscape(np.empty((0, 2)), grid, 2) == 0)


def test_betti_curve_counts_bars_alive():
    grid = np.array([0.0, 1.0, 2.0, 3.0])
    dgm = np.array([[0.0, 2.0], [1.0, 3.0], [0.0, np.inf]])
    np.testing.assert_array_equal(betti_curve(dgm, grid), [2, 3, 2, 1])


def test_make_grid():
    g = make_grid({"start": 0, "stop": 1, "n_points": 5})
    np.testing.assert_allclose(g, [0, 0.25, 0.5, 0.75, 1])
    with pytest.raises(ValueError):
        make_grid({"start": 1, "stop": 0, "n_points": 5})
    with pytest.raises(ValueError):
        make_grid([0.0, 0.5, 0.5])


def test_scale_normalize_gives_unit_median_and_rejects_degenerate():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((50, 4)) * 7
    assert median_pairwise_distance(scale_normalize(x)) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        scale_normalize(np.ones((5, 3)))


def test_circle_has_one_long_h1_bar_and_diagram_scales_linearly():
    theta = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    ring = np.c_[np.cos(theta), np.sin(theta)]
    h1 = rips_diagrams(ring)[1]
    assert len(h1) >= 1 and (h1[:, 1] - h1[:, 0]).max() > 0.8
    h1_scaled = rips_diagrams(3.0 * ring)[1]
    np.testing.assert_allclose(np.sort(h1_scaled[:, 1]), np.sort(3.0 * h1[:, 1]), rtol=1e-6)


def test_patient_topology_is_scale_invariant_and_averages_subsamples(cfg: Config):
    cfg.decisions.lock("landscape_grid", {"start": 0.0, "stop": 1.6, "n_points": 40}, "test")
    cfg.decisions.lock("landscape_n_levels", 2, "test")
    cfg.decisions.lock("use_pca", False, "test")
    rng = np.random.default_rng(1)
    z = rng.standard_normal((200, 8))
    idx = np.stack([rng.choice(200, 60, replace=False) for _ in range(3)])
    a = patient_topology(cfg, z, idx)
    b = patient_topology(cfg, 5.0 * z, idx)
    # ripser works in float32, so rescaling changes values at the ~1e-7 level; step functions
    # (Betti curves) may differ by one bar at a grid point sitting exactly on a birth or death
    for key in ("landscape_h0_norm", "landscape_h1_norm"):
        np.testing.assert_allclose(a[key], b[key], atol=1e-6)
    for key in ("betti_h0_norm", "betti_h1_norm"):
        assert np.mean(np.abs(a[key] - b[key])) < 0.05
    assert a["landscape_h1_norm"].shape == (2, 40) and a["betti_h0_norm"].shape == (1, 40)
    assert b["scale"][0] == pytest.approx(5.0 * a["scale"][0])
    assert "landscape_h0_raw" not in a  # no raw scale locked
    cfg.decisions.lock("pca_n_components", 8, "test")


def test_patient_topology_refuses_pca_until_projector_exists(cfg: Config):
    cfg.decisions.lock("landscape_grid", {"start": 0.0, "stop": 1.6, "n_points": 40}, "test")
    cfg.decisions.lock("landscape_n_levels", 2, "test")
    cfg.decisions.lock("use_pca", True, "test")
    with pytest.raises(NotImplementedError):
        patient_topology(cfg, np.zeros((10, 3)), np.arange(10)[None, :])
