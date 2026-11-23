import numpy as np
import pandas as pd

from eegtda.stats.secondary import temporal_endpoint_test


def _setup(n=500, seed=0):
    rng = np.random.default_rng(seed)
    bench = pd.DataFrame({"spread": rng.standard_normal(n), "pr": rng.standard_normal(n)})
    cov = pd.DataFrame({"male": rng.integers(0, 2, n).astype(float)})
    autocorr = rng.standard_normal(n)
    return rng, bench, cov, autocorr


def _ordinal(latent):
    return np.digitize(latent, [-1.5, -0.5, 0.5, 1.5]) + 1


def test_recurrence_that_adds_beyond_autocorrelation_is_detected():
    rng, bench, cov, autocorr = _setup()
    rec = rng.standard_normal(len(bench))
    y = _ordinal(0.8 * rec + 0.5 * autocorr + rng.logistic(size=len(bench)))
    temporal = pd.DataFrame({"recurrence_scalar": rec, "leave_and_return": rng.standard_normal(len(bench)), "autocorr_scalar": autocorr})
    out = temporal_endpoint_test(temporal, y, bench, cov, ordinal=True)
    assert out["recurrence_scalar"]["lr_test"]["p"] < 1e-6 and out["recurrence_scalar"]["coef_per_sd"] > 0.4
    assert out["leave_and_return"]["lr_test"]["p"] > 0.01  # an uninformative secondary scalar


def test_recurrence_that_is_just_autocorrelation_gets_no_credit():
    rng, bench, cov, autocorr = _setup(seed=1)
    y = _ordinal(1.0 * autocorr + rng.logistic(size=len(bench)))
    rec = autocorr + 0.2 * rng.standard_normal(len(bench))  # recurrence scalar mirrors the comparator
    temporal = pd.DataFrame({"recurrence_scalar": rec, "leave_and_return": rec, "autocorr_scalar": autocorr})
    out = temporal_endpoint_test(temporal, y, bench, cov, ordinal=True)
    assert out["recurrence_scalar"]["lr_test"]["p"] > 0.01


def test_missing_values_are_counted_and_missing_columns_reported():
    rng, bench, cov, autocorr = _setup(seed=2)
    y = _ordinal(rng.logistic(size=len(bench)))
    rec = rng.standard_normal(len(bench))
    rec[:25] = np.nan
    temporal = pd.DataFrame({"recurrence_scalar": rec, "autocorr_scalar": autocorr})
    out = temporal_endpoint_test(temporal, y, bench, cov, ordinal=True)
    assert out["recurrence_scalar"]["n_missing"] == 25 and out["recurrence_scalar"]["n"] == len(y) - 25
    assert out["leave_and_return"]["available"] is False
