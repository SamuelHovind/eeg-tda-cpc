"""The two extra scripts, on made-up numbers."""

import csv
import sys

import numpy as np
import pytest

from .conftest import REPO

sys.path.insert(0, str(REPO / "scripts"))
import head_map  # noqa: E402
import topology_steps  # noqa: E402

THREE = ("CPC 1-2", "CPC 3", "CPC 4-5")


def test_head_map_finds_the_side_and_draws(tmp_path):
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(0)
    y = np.repeat([0.0, 1, 2], [40, 25, 45])
    x = rng.normal(size=(110, 1, 19, 5)) + 0.5 * rng.normal(size=(110, 2, 19, 5))
    left = [head_map.ELECTRODES.index(e) for e in head_map.LEFT]
    x[:, :, left, 0] += y[:, None, None]
    names = ("total", "number", "entropy", "longest", "landscape")
    rs = head_map.rows(x, names, THREE, y, np.zeros((110, 1)), 20, 100, 1)
    get = {(r["measure"], r["place"]): r for r in rs}
    assert get["total", "left"]["trend_low"] > 0.5 > abs(get["total", "right"]["trend_sd_per_step"])
    assert get["total", "O1"]["CPC 3 n"] == 25 and get["total", "O1"]["reliability"] > 0.7
    few = head_map.rows(x[:70], names, THREE, np.repeat([0.0, 1, 2], [40, 3, 27]), np.zeros((70, 1)), 20, 100, 1)
    assert few[0]["CPC 1-2 n"] == "" and "trend_low" not in few[0]
    for i, r in enumerate((rs, few)):
        with open(tmp_path / f"{i}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(r[0]))
            w.writeheader()
            w.writerows(r)
        assert head_map.main(["--draw", str(tmp_path / f"{i}.csv")]) == 0 and (tmp_path / f"{i}.png").exists()


def test_the_steps_tell_loops_from_building_blocks():
    rng = np.random.default_rng(1)
    n = 240
    k, b, loop = rng.normal(size=(n, 3)), rng.normal(size=(n, 3)), rng.normal(size=(n, 2))
    y = np.digitize(k[:, 0] + 1.5 * loop[:, 0] + rng.logistic(size=n), [-0.5, 0.5])
    auc, gain = topology_steps.ladder(y, np.zeros((n, 0)), {"K": k, "B": b, "L": loop}, 1, 200, 2)
    assert auc["classical + loops"][0] > auc["classical"][0] and gain["K", "KB"][1] < 0
    assert topology_steps.reading(gain).startswith("The loops improve the prediction beyond")
