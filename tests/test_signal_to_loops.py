"""Stages 2-4 on made-up signals with a known answer."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from eegtda.benchmarks.graph_measures import clique_features, modularity, weights
from eegtda.benchmarks.signal_measures import SIGNAL_MEASURES, SPATIAL_MEASURES, signal_measures
from eegtda.connectivity import stage as stage3
from eegtda.connectivity.pooled import (
    balanced_signs,
    block_stats,
    choose_windows,
    estimate,
    subepoch_spectra,
)
from eegtda.paths import Paths
from eegtda.preprocessing.harmonize import bipolar
from eegtda.topology import delay, m1, one_electrode
from eegtda.topology.graph_topology import EDGES, N_EDGES, edge_ranks, loop_bars, residual
from eegtda.windows import stage as stage2
from eegtda.windows.background import suppression_fraction

FS = 128.0


def coloured(rng, shape, a=0.9):
    from scipy.signal import lfilter

    return lfilter([1], [1, -a], rng.normal(size=shape), axis=-1) * 5


@pytest.fixture
def patient(cfg, tmp_path):
    """One patient with 12 minutes; T7 follows C3 with a lag at 10 Hz and at 2 Hz."""
    cfg = dataclasses.replace(cfg, root=tmp_path, analysis_minutes=8,
                              delay=dataclasses.replace(cfg.delay, one_electrode_segments=2, one_electrode_points=60, n_points=60))
    paths, rng, t = Paths.from_config(cfg), np.random.default_rng(1), np.arange(int(12 * 60 * FS)) / FS
    x = coloured(rng, (19, t.size))
    for f in (10, 2):
        drift = np.cumsum(rng.normal(size=t.size)) * 0.02
        x[8] += 25 * np.sin(2 * np.pi * f * t + drift)
        x[7] += 25 * np.sin(2 * np.pi * f * t + drift - 1.2)
    paths.harmonized("r1").parent.mkdir(parents=True)
    np.save(paths.harmonized("r1"), x.astype(np.float32))
    paths.harmonized_meta("r1").write_text(json.dumps({"sfreq_hz": FS}))
    n = t.size // 640
    np.savez(paths.harmonized_qc("r1"), flat_fraction=np.zeros(n), mains_ratio=np.zeros(n), mains_uv=np.zeros(n), bin_s=5.0)
    paths.cohort_dir.mkdir(parents=True)
    pd.DataFrame([{"recording_id": "r1", "patient_id": "p", "file_order": 0, "days_from_arrest": 1.0, "analysed": True}]
                 ).to_parquet(paths.recordings_table)  # fmt: skip
    stage2.run(cfg, "p")
    return cfg, paths, pd.read_parquet(paths.windows("p"))


def test_coupling_is_found_and_every_minute_gives_the_same_amount(patient):
    cfg, _, table = patient
    assert table["usable"].all() and len(table) == 12 and (table["suppression_fraction"] == 0).all()
    a = stage3.connectivity_for_patient(cfg, "p", table)
    pair = int(np.flatnonzero((EDGES == (7, 8)).all(axis=1))[0])
    for band in ("ta", "alpha", "delta"):
        assert a[f"pn_{band}_z"].argmax() == pair and a[f"pn_{band}_surrogates"][:, pair].max() < a[f"pn_{band}_z"][pair]
    assert a["pn_n_blocks"].tolist() == [24, 24]  # 8 minutes of 6 blocks, whatever was clean
    assert a["dl_x"].shape[1:] == (19, 640) and a["pn_signal"].shape == (len(SIGNAL_MEASURES),)
    assert a["dl_spatial_halves"].shape == (2, len(SPATIAL_MEASURES)) and np.isfinite(a["dl_spatial"]).all()
    assert a["pn_span_min_halves"].tolist() == [4, 4] and a["pn_suppression_halves"].tolist() == [0, 0]
    assert stage3.connectivity_for_patient(dataclasses.replace(cfg, analysis_minutes=14), "p", table) == {}


@pytest.mark.parametrize(("flat_s", "burst_s"), [(0.55, 0.45), (0.6, 0.9), (1.0, 0.5), (2.0, 1.0), (5.0, 2.0)])
def test_the_whole_flat_stretch_counts_as_suppressed(cfg, flat_s, burst_s):
    """Stretches of known length, also shorter than two local windows; under half a second they do not count."""
    def share(flat_s):
        burst = (np.arange(int(60 * FS)) / FS) % (flat_s + burst_s) >= flat_s
        x = np.where(burst, 100 * np.resize([1.0, -1.0], burst.size), 0.0)
        return suppression_fraction(np.tile(x, (18, 1)), FS, cfg.windows.background), 1 - burst.mean()

    found, true = share(flat_s)
    assert found == pytest.approx(true, abs=0.03)
    assert share(0.4)[0] == 0


def test_only_pieces_without_a_dirty_neighbour_are_used():
    clean, starts = np.ones(59, bool), np.arange(59) * 128
    clean[10] = False
    s, c = stage3.delta_pieces(clean, starts, 256, 7680, 512)
    assert len(s) == 29 and all(not ok or a + 512 <= 1280 or a >= 1536 for a, ok in zip(s, c)) and c.sum() == 27
    x = np.zeros((19, 7680))
    assert len(delay.clean_segments(x, clean, starts, 256, 640)) == 11
    p = stage3.pick(clean, 50, 8, np.random.default_rng(0))
    assert p.size == 48 and 10 not in p and (np.diff(p) > 0).all()


def test_one_bad_electrode_does_not_hide_suppression(cfg):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(19, 7680)) * 0.7
    assert suppression_fraction(bipolar(x), FS, cfg.windows.background) > 0.99
    x[3, ::128] += 200  # a loose electrode
    assert suppression_fraction(bipolar(x), FS, cfg.windows.background) > 0.99
    x += rng.normal(size=7680) * 50  # a disturbed reference electrode
    assert suppression_fraction(bipolar(x), FS, cfg.windows.background) > 0.99
    assert suppression_fraction(bipolar(coloured(rng, (19, 7680)) * 3), FS, cfg.windows.background) < 0.05


def test_balanced_signs_cancel_a_steady_coupling():
    s = balanced_signs(12, 50, np.random.default_rng(0))
    assert (s.sum(axis=1) == 0).all() and (s[:, 0] == 1).all() and len({tuple(v) for v in s}) == 50
    rng, t = np.random.default_rng(1), np.arange(7680) / FS
    x = np.stack([np.sin(2 * np.pi * 10 * t), np.sin(2 * np.pi * 10 * t - 1)]) + 0.3 * rng.normal(size=(2, 7680))
    spec, f = subepoch_spectra(x, FS, (4, 13), 256, np.arange(59) * 128)
    b, at = block_stats(spec, 8), f == 10
    assert estimate(**b, bins=at)[0] > 0.9
    q = {k: v[:6] for k, v in b.items()}
    assert np.abs(estimate(**q, signs=balanced_signs(6, 10, rng), bins=at)).max() < 0.1


def test_minutes_come_from_the_closest_run_of_one_recording():
    t = pd.DataFrame({"usable": True, "start_s": [0, 60, 120, 0, 60, 300], "stop_s": [60, 120, 180, 60, 120, 360],
                      "days_from_arrest": 1.0, "recording_id": list("aaabbb"), "file_order": [0, 0, 0, 1, 1, 1]})  # fmt: skip
    t.loc[1, "usable"] = False
    pos, info = choose_windows(t, 2)
    assert pos.tolist() == [3, 4] and info["span_min"] == 2 and info["n_recordings"] == 1
    assert choose_windows(t, 6)[0].size == 0


def ring(nodes, strength=1.0):
    z = np.random.default_rng(0).normal(size=N_EDGES) * 0.01
    for a, b in zip(nodes, nodes[1:] + nodes[:1]):
        z[(EDGES == (min(a, b), max(a, b))).all(axis=1)] += strength
    return z


def test_loops_of_a_network():
    bars = loop_bars(edge_ranks(ring([0, 4, 9, 14, 17, 7])))
    assert bars[bars[:, 0] == 6].size  # the ring closes with its sixth link
    z = np.random.default_rng(1).normal(size=N_EDGES)
    level = np.random.default_rng(2).normal(size=19)
    assert np.allclose(residual(z), residual(z + level[EDGES[:, 0]] + level[EDGES[:, 1]]))
    b = loop_bars(edge_ranks(z))  # the number of loops at every rank by the Euler identity, up to 4-cliques
    assert (b[:, 1] > b[:, 0]).all() and b.min() >= 1 and b.max() <= N_EDGES
    full = clique_features(np.arange(N_EDGES, dtype=float))
    assert full.size == 17 and modularity(weights(np.full(N_EDGES, 0.5))) < 0.01


def test_loops_of_five_or_more_electrodes():
    long, size = m1.longest_loops(np.array([ring([0, 4, 9, 14], 5), ring([0, 4, 9, 14, 17], 5), ring([0, 4, 9, 14, 17, 7], 5)]))
    assert size.tolist() == [4, 5, 6]
    all_loops = [m1.summary(ring(n, 5))[m1.STANDARD.index("longest_avg")] for n in ([0, 4, 9, 14], [0, 4, 9, 14, 17], [0, 4, 9, 14, 17, 7])]
    assert long[0] < 0.5 * all_loops[0] and np.allclose(long[1:], all_loops[1:])  # one source pair gives a loop of 4
    from scipy.sparse.csgraph import shortest_path

    z = np.random.default_rng(1).normal(size=(3, N_EDGES))
    ranks = np.array([edge_ranks(residual(v)) for v in z])
    got = m1.cycle_lengths(ranks)
    for r, g in zip(ranks, got):  # against an independent shortest-path routine
        for k in (5, 20, 40, 90, 171):
            a, b = EDGES[r == k][0]
            net = np.zeros((19, 19))
            net[tuple(EDGES[r < k].T)] = 1
            assert g[k - 1] == shortest_path(net, directed=False, unweighted=True)[a, b] + 1


def test_the_new_readout_leaves_the_others_as_they_were():
    s = np.random.default_rng(0).normal(size=(30, N_EDGES)) * 0.01
    a, b = (m1.score(ring([0, 4, 9, 14, 17, 7], 0.1), s, np.random.default_rng(1), long_loops=on) for on in (False, True))
    assert all(np.array_equal(a[k], b[k]) for k in a) and {k for k in b if k not in a} == {f"longest5_avg{t}" for t in ("", "_p_upper", "_p_lower")}
    assert b["longest5_avg"] > 0.5 and b["longest5_avg_p_upper"] < 0.05
    four = m1.score(ring([0, 4, 9, 14], 0.1), s, np.random.default_rng(1), long_loops=True)
    assert four["longest_avg_p_upper"] < 0.05 < four["longest5_avg_p_upper"]


def test_a_centred_dot_knows_only_the_shape():
    rng, t = np.random.default_rng(0), np.arange(640) / FS
    x = np.sin(2 * np.pi * 2 * t) + 0.05 * rng.normal(size=640)
    d = lambda v, c: delay.distances(v[None], 8, 7, 100, centred=c)  # noqa: E731
    assert np.allclose(d(x, True), d(3 * x + 50, True), atol=1e-4) and not np.allclose(d(x, False), d(3 * x, False))
    assert d(x, True).max() <= 2 + 1e-9


def test_a_ring_of_neighbours_is_seen_without_the_distance_correction():
    rng, rim = np.random.default_rng(3), [0, 1, 6, 11, 16, 18, 17, 12, 7, 2]
    s = rng.normal(size=(30, N_EDGES)) * 0.01
    out = {d: m1.score(ring(rim, 0.1), s, rng, d)["longest_avg"] for d in (False, True)}
    assert out[False] > 0.4 and out[False] > 1.5 * out[True]


def test_the_five_measures_say_what_their_names_say():
    at = m1.STANDARD.index
    z = np.random.default_rng(4).normal(size=N_EDGES)
    d, s = m1.bar_ranks(z), m1.summary(z)
    x = (d[:, 1] - d[:, 0]) / N_EDGES
    assert s[at("spread_avg")] == pytest.approx(np.sqrt(np.mean((x - x.mean()) ** 2))) and s[at("place_avg")] == pytest.approx(d[:, 0].mean() / N_EDGES)
    rest = s[len(m1.STANDARD) + N_EDGES :]
    image, land = rest[: m1.IMAGE_BINS**2], rest[m1.IMAGE_BINS**2 :].reshape(m1.LAYERS, -1)
    assert image.sum() == len(d) and (np.diff(land, axis=0) <= 0).all()
    bars, grid = np.array([[0.0, 4.0], [1.0, 3.0]]), np.linspace(0, 4, 401)
    both = m1.layers(bars, grid, 5)
    assert both[0].max() == 2 and both[1].max() == 1 and both[2:].max() == 0
    assert both.sum() * 0.01 == pytest.approx((4**2 + 2**2) / 4, rel=1e-3)  # the area `landscape` measures
    rng, t = np.random.default_rng(0), np.arange(640) / FS
    c = one_electrode.cloud(delay.distances((np.sin(2 * np.pi * 6 * t) + 0.1 * rng.normal(size=640))[None], 5, 7, 100))
    k, g = len(one_electrode.NAMES), one_electrode.GRID.size
    assert c.size == k + one_electrode.N_PICTURES and c[k + g : k + g + one_electrode.IMAGE_BINS**2].sum() == c[one_electrode.NAMES.index("number")]


def test_stage4_reports_every_band(patient):
    cfg, _, table = patient
    from eegtda.topology.stage import topology_for_patient

    conn = stage3.connectivity_for_patient(cfg, "p", table)
    conn = {k: v[..., :12, :] if k.endswith("surrogates") else v for k, v in conn.items()}
    r = topology_for_patient(cfg, "p", conn)
    for b in ("ta", "dist", "theta", "alpha", "delta"):
        assert np.isfinite(r[f"m1_{b}_total_avg"]) and r[f"m1_{b}_total_avg_half"].shape == (2,)
    assert np.isfinite(r["e1_total"]) and np.isfinite(r["dl_total"]) and np.isfinite(r["dl_betti0"])
    for k in ("m1_ta_spread_avg", "m1_ta_place_avg", "e1_spread", "e1_place"):
        assert np.isfinite(r[k]) and r[f"{k}_half"].shape == (2,)
    assert r["m1_ta_image"].shape == (19, 19) and r["e1_image"].shape == (30, 30) and "m1_theta_image" not in r
    assert r["m1_ta_landscape_layers"].shape == (5, 57) and r["e1_landscape_layers"].shape == (5, 61)


def test_signal_loops_know_a_rhythm_from_noise_and_need_enough_pieces():
    rng, t = np.random.default_rng(0), np.arange(640) / FS
    one = lambda y, lag: one_electrode.cloud(delay.distances(y[None], lag, 7, 100))[: len(one_electrode.NAMES)]  # noqa: E731
    rhythm, noise = one(np.sin(2 * np.pi * 6 * t), 5), one(rng.normal(size=640), 3)
    at = one_electrode.NAMES.index
    assert rhythm[at("longest")] > 3 * noise[at("longest")] and rhythm[at("entropy")] < noise[at("entropy")]
    x = coloured(rng, (30, 2, 640))
    conn = {"dl_x": x, "dl_half": np.repeat([0, 1], 15)}
    r = one_electrode.patient_readouts(conn, rng, n_points=60, n_segments=6)
    assert abs(r["e1_total"]) < 0.25 * r["e1_total_raw"]  # a linear signal equals its surrogates
    assert np.isfinite(r["e1_longest_centred"]) and r["e1_total_centred_half"].shape == (2,)
    assert np.isnan(one_electrode.patient_readouts({"dl_x": x[:20], "dl_half": np.repeat([0, 1], 10)}, rng)["e1_total"])


def test_surrogate_keeps_values_and_spectrum_and_ends_are_joined():
    rng = np.random.default_rng(0)
    y = one_electrode.end_match(np.cumsum(rng.normal(size=640)), 128)
    s = delay.surrogate(y[None], rng)[0]
    assert y.size >= 512 and np.allclose(np.sort(s), np.sort(y))
    a, b = (np.abs(np.fft.rfft(v))[1:60] for v in (y, s))
    assert np.corrcoef(np.log(a), np.log(b))[0, 1] > 0.95


def test_ordinary_signal_measures_say_what_their_names_say():
    rng, t = np.random.default_rng(0), np.arange(640) / FS
    base = coloured(rng, (20, 4, 640))
    f = lambda x: dict(zip((*SIGNAL_MEASURES, *SPATIAL_MEASURES), np.concatenate(signal_measures(x, FS))))  # noqa: E731
    a, louder = f(base), f(base * 3)
    assert np.isclose(louder["log_amplitude"] - a["log_amplitude"], np.log(3))
    assert all(np.isclose(a[k], louder[k]) for k in a if k != "log_amplitude")
    assert f(base + 20 * np.sin(2 * np.pi * 10 * t))["log_share_8_13"] > a["log_share_8_13"] + 0.5
    spikes = base.copy()
    spikes[..., 100::200] += 80 * np.where(np.arange(3) % 2, 1, -1)  # sharp waves in both directions
    assert f(spikes)["sharpness"] > a["sharpness"] + 0.5
    bursts = base * np.where((t % 2.5) < 0.6, 5, 0.3)
    assert f(bursts)["amplitude_cv"] > 2 * a["amplitude_cv"] and f(bursts)["log_kurtosis"] > a["log_kurtosis"] + 0.5
    assert np.isnan(signal_measures(base[:1], FS)[0]).all()


def test_every_electrode_has_its_own_delay():
    t, rng = np.arange(640) / FS, np.random.default_rng(0)
    f = np.array([8.0, 3.0, 3.0])  # first zero of the autocorrelation: a quarter of the period
    x = np.stack([np.sin(2 * np.pi * f[:, None] * t + rng.uniform(0, 6, (3, 1))) for _ in range(8)]) + 0.05 * rng.normal(size=(8, 3, 640))
    r = one_electrode.patient_readouts({"dl_x": x, "dl_half": np.repeat([0, 1], 4)}, rng, 7, 40, 1, 1, 4)
    assert np.allclose(r["e1_delay_half"], np.array([4, 10.7, 10.7]), atol=1.5)
