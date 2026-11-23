"""Incremental value: does topology add to the classical benchmarks? (reported on confirmation data)."""

from __future__ import annotations

import pandas as pd


def incremental_value(
    benchmarks: pd.DataFrame, topology_pcs: pd.DataFrame, outcome: pd.Series, covariates: pd.DataFrame
) -> dict[str, float]:
    """Benchmarks-only model vs benchmarks + landscape features: change in log-likelihood and
    partial R^2, with bootstrap CIs. Benchmarks: background fractions, suppression, band power,
    mean dwPLI, spread, effective dimension, NN distance, raw H0, reliability index."""
    raise NotImplementedError("Stage 11")
