import importlib

import numpy as np
import pandas as pd
import pytest

from eegtda.config import Config
from eegtda.interpretation.driver_description import (
    describe_scale_regions,
    describe_windows,
    patient_influence,
)
from eegtda.interpretation.windows_of_interest import (
    long_mst_edge_windows,
    matched_comparison_windows,
    representative_cycles,
)


def test_no_human_review_anywhere(cfg: Config):
    assert not hasattr(cfg.interpretation, "blinded_review")
    assert cfg.interpretation.windows_per_group > 0
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("eegtda.interpretation.review_export")


def test_long_mst_edges_find_the_isolated_window():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((60, 5)) * 0.1
    z[17] += 5.0  # an isolated window (artifact or abrupt regime change)
    top = long_mst_edge_windows(z, 3)
    assert 17 in set(top.loc[top["rank"] == 1, ["i", "j"]].to_numpy().ravel())
    assert list(top["rank"]) == [1, 2, 3] and top["length"].is_monotonic_decreasing


def test_representative_cycle_of_a_ring_uses_ring_windows_only():
    theta = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    ring = np.c_[np.cos(theta), np.sin(theta)]
    z = np.vstack([ring, np.random.default_rng(1).standard_normal((20, 2)) * 0.05 + 5.0])  # + a far blob
    cycles = representative_cycles(z, 1)
    assert len(cycles) == 1 and len(cycles[0]) >= 10 and cycles[0].max() < 40
    assert representative_cycles(np.random.default_rng(0).standard_normal((3, 2)), 2) is not None


def test_patient_influence_flags_the_driver_and_sums_sensibly():
    rng = np.random.default_rng(0)
    n = 80
    y = rng.integers(1, 6, n).astype(float)
    x = rng.standard_normal((n, 6))
    x[3] += 40.0 * (y[3] - 3)  # one patient with an extreme landscape drives the statistic
    infl = patient_influence(x, y)
    assert int(np.argmax(np.abs(infl))) == 3
    assert infl.shape == (n,)


def test_describe_windows_standardized_differences_and_class_mix():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"amplitude_uv": rng.normal(20, 5, 500), "background_class": rng.choice(["continuous", "suppressed"], 500)})
    sel = pd.DataFrame({"amplitude_uv": rng.normal(30, 5, 100), "background_class": ["suppressed"] * 100})
    out = describe_windows(sel, ref, ["amplitude_uv"])
    assert 1.5 < out["smd"]["amplitude_uv"] < 2.5
    assert out["class_mix"]["selected"]["suppressed"] == 1.0 and out["n_selected"] == 100


def test_matched_comparison_windows_match_class_and_bin_without_replacement():
    rng = np.random.default_rng(0)
    pool = pd.DataFrame({"background_class": ["continuous"] * 5 + ["suppressed"] * 2, "clock_bin": [0, 0, 1, 1, 1, 0, 0],
                         "window_id": range(7)})  # fmt: skip
    sel = pd.DataFrame({"background_class": ["continuous", "continuous", "suppressed", "burst_suppression"],
                        "clock_bin": [1, 1, 0, 0]})  # fmt: skip
    out = matched_comparison_windows(sel, pool, rng)
    assert list(out["matched"]) == [True, True, True, False]
    got = out[out["matched"]]
    assert list(got["background_class"]) == ["continuous", "continuous", "suppressed"]
    assert got["window_id"].is_unique


def test_describe_scale_regions_flattens_intervals_with_a_reading():
    summary = {"landscape_h1_norm": {"trend_cpc": {"p_global": 0.01, "t_crit": 3.0,
                                                    "intervals": [{"level": 1, "start": 0.85, "stop": 0.95}]},
                                      "trend_cpc_adjusted": {"p_global": 0.4, "t_crit": 3.0, "intervals": []}},
               "betti_h0_norm": {"contrast_1-2_vs_3-5": {"p_global": 0.02, "t_crit": 3.1,
                                                          "intervals": [{"level": 1, "start": 0.2, "stop": 0.5}]}}}  # fmt: skip
    rows = describe_scale_regions(summary)
    assert len(rows) == 2
    assert {r["homology"] for r in rows} == {"h0", "h1"} and all(r["reading"] for r in rows)
