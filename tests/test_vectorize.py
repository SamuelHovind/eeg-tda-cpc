import numpy as np
import pytest

from eegtda.connectivity.vectorize import edge_indices, edges_to_matrix, matrix_to_edges
from eegtda.schemas import N_CHANNELS, N_EDGES


def test_edge_count():
    assert N_CHANNELS == 19
    assert N_EDGES == 171
    assert len(edge_indices()[0]) == 171


def test_roundtrip():
    rng = np.random.default_rng(0)
    m = rng.random((N_CHANNELS, N_CHANNELS))
    a = (m + m.T) / 2
    np.fill_diagonal(a, 0.0)
    z = matrix_to_edges(a)
    assert z.shape == (N_EDGES,)
    np.testing.assert_allclose(edges_to_matrix(z), a)


def test_diagonal_value():
    z = np.arange(N_EDGES, dtype=float)
    a = edges_to_matrix(z, diagonal=1.0)
    assert np.all(np.diag(a) == 1.0)
    assert np.allclose(a, a.T)


def test_shape_errors():
    with pytest.raises(ValueError):
        matrix_to_edges(np.zeros((3, 4)))
    with pytest.raises(ValueError):
        edges_to_matrix(np.zeros(10))
