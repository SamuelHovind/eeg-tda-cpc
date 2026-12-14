"""Pipeline v2 Stage 4: within-window flag-complex topology of the 19-electrode graph."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from eegtda.connectivity.vectorize import edges_to_matrix, matrix_to_edges
from eegtda.paths import Paths
from eegtda.topology import graph_topology as gt
from eegtda.topology import stage as stage4

GRID = np.linspace(0.0, 1.0, 101)


def curve_key(kind: str, h: int, scale: str = "norm", variant: str = "") -> str:
    """Name of one curve block in a Stage 4 file (the former stats.inputs helper)."""
    return f"{kind}_h{h}_{scale}" + (f"_{variant}" if variant else "")


@pytest.fixture(scope="module")
def null():
    return gt.rank_null(19, GRID, 3, n_orders=500, seed=1)


def _cycle_window(rng):
    """Strong 4-cycle on electrodes 0-3, weak diagonals, a dense block on 4-18, weak links between."""
    w = np.zeros((19, 19))
    w[4:, 4:] = rng.uniform(0.3, 0.6, (15, 15))
    w[:4, 4:] = w[4:, :4] = 0.05
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        w[i, j] = w[j, i] = 0.9
    w[0, 2] = w[2, 0] = w[1, 3] = w[3, 1] = 0.04
    return matrix_to_edges((w + w.T) / 2)


@pytest.mark.parametrize("kind", ["norm", "raw"])
def test_persistence_matches_ripser(kind):
    ripser = pytest.importorskip("ripser").ripser
    rng = np.random.default_rng(0)
    for _ in range(30):
        f = gt.edge_filtration(rng.uniform(-0.05, 1.0, 171), kind)
        h0, h1 = gt.flag_persistence(f)
        dg = ripser(edges_to_matrix(f, 19), distance_matrix=True, maxdim=1)["dgms"]
        r1 = dg[1][dg[1][:, 1] > dg[1][:, 0]]
        np.testing.assert_allclose(np.sort(h1, axis=0), np.sort(r1, axis=0))
        r0 = np.sort(dg[0][np.isfinite(dg[0][:, 1]), 1])
        np.testing.assert_allclose(np.sort(h0[np.isfinite(h0[:, 1]), 1]), r0[r0 > 0])
        assert np.isinf(h0[:, 1]).sum() == 1 and np.all(np.isfinite(h1))


def test_filtrations():
    z = np.array([0.1, 0.9, -0.2, 0.5, 0.9, 0.3])  # 4 vertices
    np.testing.assert_allclose(gt.edge_filtration(z, "norm"), np.array([5, 1, 6, 3, 2, 4]) / 6)
    np.testing.assert_allclose(gt.edge_filtration(z, "raw"), [0.9, 0.1, 1.0, 0.5, 0.1, 0.7])
    with pytest.raises(ValueError):
        gt.edge_filtration(np.array([0.1, np.nan, 0.2]))
    with pytest.raises(ValueError):
        gt.flag_persistence(np.zeros(5))  # not a complete-graph edge count


def test_planted_loop_is_found_and_beats_the_null(null):
    z = _cycle_window(np.random.default_rng(0))
    h0, h1 = gt.flag_persistence(gt.edge_filtration(z))
    longest = h1[np.argmax(h1[:, 1] - h1[:, 0])]
    assert longest[0] == pytest.approx(4 / 171)  # born when the 4th cycle edge enters
    assert longest[1] - longest[0] > null.max_pers_h1_q95
    r = gt.window_readouts(z, GRID, 3, null)
    assert float(r["n_bars_above_null"]) >= 1
    assert float(r["max_pers_h1"]) == pytest.approx(longest[1] - longest[0])


def test_random_windows_have_no_excess_and_noise_attenuates(null):
    rng = np.random.default_rng(3)
    auc = [
        float(gt.window_readouts(rng.uniform(0, 1, 171), GRID, 3, null)["auc_excess_h1"])
        for _ in range(200)
    ]
    assert abs(np.mean(auc)) < 3 * np.std(auc) / np.sqrt(len(auc)) + 0.02
    z = _cycle_window(rng)
    clean = float(gt.window_readouts(z, GRID, 3, null)["auc_excess_h1"])
    noisy = np.mean(
        [
            float(gt.window_readouts(z + rng.normal(0, 5, 171), GRID, 3, null)["auc_excess_h1"])
            for _ in range(100)
        ]
    )
    assert abs(clean) > 0.3
    assert abs(noisy) < 0.35 * abs(clean)  # noise pushes the readout to the null, not away from it


def test_rank_null_shape_and_peak(null):
    b1 = null.curves["betti_h1"][0]
    assert b1.shape == GRID.shape and b1[0] == 0 and b1[-1] == 0
    assert 8 < b1.max() < 15 and 0.15 < GRID[np.argmax(b1)] < 0.4
    np.testing.assert_allclose(null.curves["betti_h0"][0][0], 19.0)


def test_persistent_laplacian_nullity_is_persistent_betti():
    rng = np.random.default_rng(5)
    for _ in range(10):
        f = gt.edge_filtration(rng.uniform(0, 1, 171))
        _, h1 = gt.flag_persistence(f)
        for a, b in [(0.2, 0.3), (0.3, 0.45), (0.25, 0.25)]:
            lam, nul = gt.pl_summary(f, a, b)
            assert nul == int(((h1[:, 0] <= a) & (h1[:, 1] > b)).sum())
            assert lam >= 0
    with pytest.raises(ValueError):
        gt.persistent_laplacian_1(f, 0.5, 0.4)


def test_select_windows():
    rng = np.random.default_rng(0)
    assert gt.select_windows(9, 10, rng) is None
    idx = gt.select_windows(25, 10, rng)
    assert idx.size == 10 and len(set(idx)) == 10 and np.all(np.diff(idx) > 0) and idx.max() < 25


def test_patient_readouts_contract_and_noise(null):
    rng = np.random.default_rng(1)
    z = np.stack([_cycle_window(rng) + rng.normal(0, 0.02, 171) for _ in range(6)])
    out = gt.patient_graph_topology(z, GRID, 3, null, ((0.3, 0.4),))
    for variant in ("", "excess", "static", "static_excess"):
        for h in (0, 1):
            assert out[curve_key("betti", h, "norm", variant)].shape == (1, GRID.size)
            assert out[curve_key("landscape", h, "norm", variant)].shape == (3, GRID.size)
    for h in (0, 1):
        assert (
            curve_key("betti", h, "raw") in out
            and curve_key("landscape", h, "raw", "static") in out
        )
    assert out["window_auc_excess_h1"].shape == (6,)
    assert float(out["scalar_mean_w"]) == pytest.approx(z.mean())
    assert "scalar_pl_lambda_0.3_0.4" in out and int(out["n_windows"]) == 6
    same = gt.patient_graph_topology(z, GRID, 3, null, halves=np.stack([z, z], axis=1))
    assert float(same["noise_var_auc_excess_h1"]) == 0.0
    noisy = np.stack([z + rng.normal(0, 0.1, z.shape), z + rng.normal(0, 0.1, z.shape)], axis=1)
    diff = gt.patient_graph_topology(z, GRID, 3, null, halves=noisy)
    assert float(diff["noise_var_auc_excess_h1"]) > 0
    with pytest.raises(ValueError):
        gt.patient_graph_topology(z, GRID, 3, null, halves=noisy[:, :1])


def test_module_is_numpy_only():
    tree = ast.parse(Path(gt.__file__).read_text())
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add(n.module or "")
    assert mods <= {
        "__future__",
        "dataclasses",
        "functools",
        "statistics",
        "zlib",
        "typing",
        "numpy",
        "eegtda.topology.landscapes",
    }


# ---- Stage 4 runner ---------------------------------------------------------------------------------
def _write_conn(cfg_pilot, pid, n_windows, n_usable, rng, surrogates=True):
    paths = Paths.from_config(cfg_pilot)
    paths.connectivity(pid).parent.mkdir(parents=True, exist_ok=True)
    arrays = {"window_id": np.arange(n_windows) + 100}
    for band in cfg_pilot.connectivity.bands_hz:
        z = np.stack([_cycle_window(rng) + rng.normal(0, 0.02, 171) for _ in range(n_windows)])
        usable = np.zeros(n_windows, dtype=bool)
        usable[:n_usable] = True
        arrays[f"z_{band}"] = z
        arrays[f"usable_{band}"] = usable
        arrays[f"z_{band}_halves"] = np.stack([z + 0.01, z - 0.01], axis=1)
    if surrogates:  # Stage 3 stores them for the primary band; NaN where a window was unusable
        s = np.full((n_windows, cfg_pilot.connectivity.n_surrogates, 171), np.nan, np.float32)
        s[:n_usable] = rng.normal(0, 0.02, (n_usable, s.shape[1], 171))
        arrays[f"surrogates_{cfg_pilot.decisions.get('band')}"] = s
    np.savez(paths.connectivity(pid), **arrays)
    return paths


def test_stage4_writes_topology_with_altband_and_noise(cfg_pilot, fast_topology):
    paths = _write_conn(cfg_pilot, "P1", 14, 12, np.random.default_rng(2))
    stage4.run(cfg_pilot, "P1")
    with np.load(paths.topology("P1")) as npz:
        keys = set(npz.files)
        assert {
            curve_key("landscape", h, "norm", v) for h in (0, 1) for v in ("", "excess")
        } <= keys
        assert curve_key("betti", 1, "norm", "excess_altband") in keys
        # window mean: all 12 usable windows (ids 100-111); static: the fixed analysis_minutes 8
        assert int(npz["n_windows"]) == 12
        sel, static = npz["selected_window_id"], npz["static_window_id"]
        assert sel.size == 12 and sel.max() < 112
        assert static.size == 8 and set(static) <= set(sel)
        assert "noise_var_auc_excess_h1" in keys and "noise_var_mean_w_altband" in keys
        assert bool(npz["cand_has_surrogates"])
        assert np.isfinite(float(npz["cand_residperm_surr_static_auc"]))
        assert not any(k.startswith("cand_") and k.endswith("_altband") for k in keys)
    # same seed -> same windows
    first = np.load(paths.topology("P1"))["selected_window_id"].copy()
    stage4.run(cfg_pilot, "P1")
    np.testing.assert_array_equal(np.load(paths.topology("P1"))["selected_window_id"], first)


def test_stage4_refuses_stage3_output_without_surrogates(cfg_pilot, fast_topology):
    _write_conn(cfg_pilot, "P3", 14, 12, np.random.default_rng(4), surrogates=False)
    with pytest.raises(ValueError, match="rerun Stage 3"):
        stage4.run(cfg_pilot, "P3")


def test_stage4_excludes_patients_with_too_few_windows(cfg_pilot, fast_topology):
    paths = _write_conn(cfg_pilot, "P2", 14, 7, np.random.default_rng(3))
    stage4.run(cfg_pilot, "P2")
    assert not paths.topology("P2").exists()
    marker = json.loads(paths.topology("P2").with_suffix(".excluded.json").read_text())
    assert marker == {"usable_windows": 7, "required": 8}
    with pytest.raises(FileNotFoundError):
        stage4.run(cfg_pilot, "nobody")


def test_stage4_needs_locked_decisions(cfg):
    with pytest.raises(Exception, match="not locked"):
        stage4.settings(cfg)
