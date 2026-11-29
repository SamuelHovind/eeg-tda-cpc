import numpy as np
import pytest

from eegtda.topology.landscapes import betti_curve, make_grid, persistence_landscape
from eegtda.topology.normalize import median_pairwise_distance, scale_normalize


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
