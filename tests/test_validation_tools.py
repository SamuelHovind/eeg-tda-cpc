import numpy as np
import pytest

from eegtda.validation.gaussian_null import excess_over_null, gaussian_null_clouds
from eegtda.validation.surrogates import phase_randomize


@pytest.mark.parametrize("n", [1000, 1001])  # even and odd lengths (Nyquist handling)
def test_phase_randomize_preserves_spectrum_and_cross_spectrum(n):
    rng = np.random.default_rng(0)
    common = rng.standard_normal(n)
    x = np.vstack([common + 0.5 * rng.standard_normal(n), common + 0.5 * rng.standard_normal(n)])
    s = phase_randomize(x, np.random.default_rng(1))

    assert s.shape == x.shape
    assert not np.allclose(s, x)
    X, S = np.fft.rfft(x, axis=-1), np.fft.rfft(s, axis=-1)
    np.testing.assert_allclose(np.abs(S), np.abs(X), rtol=1e-8, atol=1e-8)  # power spectra
    np.testing.assert_allclose(S[0] * S[1].conj(), X[0] * X[1].conj(), rtol=1e-8, atol=1e-8)  # coupling


def test_gaussian_null_matches_moments():
    rng = np.random.default_rng(0)
    mix = rng.standard_normal((3, 3))
    z = rng.standard_normal((400, 3)) @ mix + np.array([1.0, -2.0, 0.5])
    null = gaussian_null_clouds(z, n_draws=50, rng=np.random.default_rng(1))
    assert null.shape == (50, 400, 3)
    pooled = null.reshape(-1, 3)
    np.testing.assert_allclose(pooled.mean(0), z.mean(0), atol=0.15)
    np.testing.assert_allclose(np.cov(pooled, rowvar=False), np.cov(z, rowvar=False), atol=0.3)


def test_excess_over_null():
    real = np.array([1.0, 2.0, 3.0])
    null = np.array([[0.0, 1.0, 1.0], [2.0, 1.0, 3.0]])
    np.testing.assert_allclose(excess_over_null(real, null), [0.0, 1.0, 1.0])
