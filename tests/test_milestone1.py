import json

import numpy as np
import pandas as pd
import pytest

from eegtda.benchmarks.graph_measures import modularity
from eegtda.connectivity.pooled import (
    balanced_signs,
    block_stats,
    choose_windows,
    estimate,
    pair_dominance,
    patient_network,
    signed_coupling,
)
from eegtda.milestone1 import analyse, longest_minutes, reliability, spearman, uniqueness
from eegtda.topology.m1 import (
    CANDIDATES,
    READOUTS,
    loop_nodes,
    patient_readouts,
    plant_ring,
    summary,
    thresholds,
)
from eegtda.topology.one_electrode import MEASURES, N_VECTOR, NAMES, key

RULES = {"population_suppression_max": 0.5,
         "gates": {"min_excess": 0.10, "max_lower_tail": 0.075, "min_reliability": 0.5, "min_unique": 0.25}}  # fmt: skip
EDGE = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(*np.triu_indices(19, 1)))}


def _spec(rng, k=48, c=19, f=8, lagged=0.0):
    x = rng.normal(size=(k, c, f)) + 1j * rng.normal(size=(k, c, f))
    if lagged:  # channel 1 copies channel 0 with a quarter-cycle lag in every sub-epoch
        x[:, 1] += lagged * 1j * x[:, 0]
    return x


def _patient(rng, i, lagged=0.0, n_surr=40, sources=None):
    specs = [_spec(rng, lagged=lagged) for _ in range(8)]
    if sources is not None:  # one lagged source pair, volume-conducted: topographies (19, 2)
        for x in specs:
            s = rng.normal(size=(48, 8)) + 1j * rng.normal(size=(48, 8))
            x += s[:, None] * sources[None, :, :1] + 1j * s[:, None] * sources[None, :, 1:]
    stats, power = [block_stats(x, 8) for x in specs], [(np.abs(x) ** 2).sum(axis=0) for x in specs]
    pn = patient_network(stats, n_surr, rng, {"ta": None, "theta": np.arange(8) < 4, "alpha": np.arange(8) >= 4})
    conn = {f"pn_{k}": v for k, v in pn.items()}
    conn.update({
        "pn_ta_signed": signed_coupling(stats, power),
        "pn_ta_signed_halves": np.stack([signed_coupling(stats[:4], power[:4]), signed_coupling(stats[4:], power[4:])]),
        "pn_signal": rng.normal(size=14), "pn_signal_halves": rng.normal(size=(2, 14)),
        "pn_pair_count": np.array(0.0), "pn_pair_count_halves": np.zeros(2),
        "pn_ta_windows": np.stack([estimate(**s) for s in stats]), "pn_freqs": np.arange(8.0) + 4,
        "pn_z_by_freq": np.zeros(8), "pn_power_by_freq": np.full(8, 1 / 8),
        "pn_amplitude": np.array(20.0 + i), "pn_suppression": np.array(0.1), "pn_mixed_days": np.array(0.0),
        "pn_n_recordings": np.array(1.0), "pn_span_min": np.array(8.0 + i % 3),
        "pn_recorded_min": np.array(20.0 + i % 5), "pn_usable_min": np.array(15.0 + i % 4),
    })  # fmt: skip
    dl = {k + s: 5 + rng.normal(size=() if "half" not in s else 2)
          for k in [*map(key, MEASURES), *(f"e1_{c}_surr" for c in NAMES)] for s in ("", "_half")}  # fmt: skip
    dl = {**dl, "dl_betti0": np.array(1.0), "e1_delay_half": np.full((2, 19), 5.0), "e1_n_half": np.array([20, 20]),
          "e1_vec": rng.normal(size=N_VECTOR), "e1_vec_surr": rng.normal(size=N_VECTOR),
          "dl_spatial": rng.normal(size=28), "dl_spatial_halves": rng.normal(size=(2, 28))}
    return {**conn, **dl, **patient_readouts(conn, rng), "id": f"P{i}"}


def test_balanced_signs_cancel_a_stationary_coupling():
    rng = np.random.default_rng(0)
    st = block_stats(_spec(rng, lagged=1.0), 8)
    s = balanced_signs(6, 10, rng)
    assert np.allclose(s.sum(axis=1), 0) and (s[:, 0] == 1).all()
    assert len({tuple(r) for r in s}) == 10  # C(5, 3) = 10 distinct patterns
    data, surr = estimate(**st), estimate(**st, signs=s)
    assert data[0] > 0.5 and abs(surr[:, 0].mean()) < 0.05  # edge (0, 1)
    with pytest.raises(ValueError):
        balanced_signs(5, 3, rng)


def _table(starts, rec=None, day=None, usable=None):
    n = len(starts)
    s = np.asarray(starts, float) * 60
    return pd.DataFrame({"scale": "primary", "usable_b": np.ones(n, bool) if usable is None else usable,
                         "recording_id": rec or ["r1"] * n, "file_order": 0.0, "start_s": s, "stop_s": s + 60,
                         "days_from_arrest": day or [1] * n})  # fmt: skip


def test_windows_are_the_closest_run_of_one_recording():
    # usable minutes 0, 1, 5, 6, 7, 8, 20: the four closest are 5-8
    t = _table(range(21), usable=np.isin(np.arange(21), [0, 1, 5, 6, 7, 8, 20]))
    pos, info = choose_windows(t, "b", 4)
    assert pos.tolist() == [5, 6, 7, 8] and info["span_min"] == 4 and info["n_recordings"] == 1
    assert info["recorded_min"] == 21 and info["usable_min"] == 7
    assert choose_windows(_table(range(10)), "b", 4)[0].tolist() == [0, 1, 2, 3]  # ties: the earliest
    # day 1 has four only over two files, day 2 has them in one: day 2
    t = _table([0, 1, 0, 1, 0, 1, 2, 3], ["a", "a", "b", "b", "c", "c", "c", "c"], [1] * 4 + [2] * 4)
    pos, info = choose_windows(t, "b", 4)
    assert pos.tolist() == [4, 5, 6, 7] and info["mixed_days"] == 0
    pos, info = choose_windows(t.iloc[:4], "b", 4)  # several recordings: used, span unknown
    assert pos.size == 4 and info["n_recordings"] == 2 and np.isnan(info["span_min"])
    pos, info = choose_windows(_table([0, 1, 0, 1], ["a", "a", "b", "b"], [1, 1, 2, 2]), "b", 4)
    assert pos.size == 4 and info["mixed_days"] == 1
    assert choose_windows(t, "b", 9)[0].size == 0


def test_loop_summaries_and_modularity():
    ring = plant_ring(np.random.default_rng(0).normal(scale=0.01, size=171), [0, 6, 18, 11, 3], 1.0)
    longest, total, entropy, count = summary(ring)[:4]
    noise = np.array([summary(np.random.default_rng(s).normal(size=171)) for s in range(60)])
    assert longest > thresholds(noise[:, 0])[0] and count > 0 and total > 0
    assert loop_nodes(ring) == 5
    w = np.zeros((19, 19))
    for g in (range(0, 9), range(9, 19)):
        w[np.ix_(g, g)] = 1.0
    np.fill_diagonal(w, 0)
    a = w.sum(1) / w.sum()
    assert modularity(w) == pytest.approx(1 - a[:9].sum() ** 2 - a[9:].sum() ** 2)
    assert abs(modularity(np.ones((19, 19)))) < 1e-9
    nx = pytest.importorskip("networkx")
    r = np.triu(np.random.default_rng(2).random((19, 19)) ** 4, 1)
    graph = nx.from_numpy_array(r + r.T)
    parts = nx.community.greedy_modularity_communities(graph, weight="weight")
    assert modularity(r + r.T) == pytest.approx(nx.community.modularity(graph, parts, weight="weight"), abs=0.02)


def test_pair_dominance_is_one_for_a_single_lagged_pair():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=19), rng.normal(size=19)  # any two scalp topographies
    m = np.outer(a, b) - np.outer(b, a)
    assert pair_dominance(m[np.triu_indices(19, 1)]) == pytest.approx(1.0)
    assert pair_dominance(rng.normal(size=171)) < 0.5


def test_pair_count_and_signal_measures():
    from eegtda.benchmarks.signal_measures import SIGNAL_MEASURES, signal_measures
    from eegtda.connectivity.pooled import cross_blocks, pair_count

    rng = np.random.default_rng(6)
    for n_pairs in (0, 1, 2):
        a = rng.normal(size=(2 * n_pairs, 19))
        s = rng.normal(size=(96, max(n_pairs, 1), 8)) + 1j * rng.normal(size=(96, max(n_pairs, 1), 8))
        x = _spec(rng, k=96)
        for i in range(n_pairs):  # source 2i leads source 2i + 1 by a quarter cycle
            x += s[:, None, i] * a[2 * i][None, :, None] + 1j * s[:, None, i] * a[2 * i + 1][None, :, None]
        assert pair_count(cross_blocks(x - x.mean(1, keepdims=True), 8), rng) == n_pairs
    t = np.arange(7680) / 128
    noise = rng.normal(size=(2, 19, 7680))
    saw = noise.copy()
    saw[:, :, ::128] += 40  # one sharp spike per second with a slow return
    for k in range(1, 30):
        saw[:, :, k::128] += 40 * np.exp(-k / 6)
    m = {k: dict(zip(SIGNAL_MEASURES, signal_measures(list(v), 128.0)))
         for k, v in {"noise": noise, "saw": saw, "alpha": noise + 5 * np.sin(2 * np.pi * 10 * t)}.items()}  # fmt: skip
    assert m["saw"]["sharpness"] > 5 * m["noise"]["sharpness"]
    assert m["alpha"]["rel_alpha"] > 0.8 > m["noise"]["rel_alpha"] and abs(m["noise"]["spectral_slope"]) < 0.1
    assert m["noise"]["permutation_entropy"] > 0.99 and all(np.isfinite(list(v.values())).all() for v in m.values())


def test_a_ring_free_lagged_pair_makes_a_four_electrode_loop():
    # documents why a loop is not evidence of a ring: two patches, one lagged source pair
    src = np.zeros((19, 2))
    src[[0, 1], 0], src[[17, 18], 1] = 1.0, 1.0
    p = _patient(np.random.default_rng(5), 0, sources=src)
    assert p["m1_ta_maxlog_p_upper"] <= 0.05 and p["m1_ta_loop_nodes"] == 4
    assert pair_dominance(p["pn_ta_signed"]) > 0.8


def test_uniqueness_is_not_faked_by_noise_and_finds_redundancy():
    rng = np.random.default_rng(0)
    n = 200
    t = rng.normal(size=(n, 3))
    x = np.stack([t + 0.3 * rng.normal(size=(n, 3)) for _ in range(2)])
    own = rng.normal(size=n)
    noise = rng.normal(size=(n, 2))
    for y, lo, hi in ((t @ [1, 1, 1], 0.0, 0.25), (own, 0.8, 1.0)):
        h = np.stack([y + 0.3 * noise[:, 0], y + 0.3 * noise[:, 1]], 1)
        u = uniqueness(h.mean(1), h, x.mean(0), x, reliability(h))
        assert lo <= u["unique"] <= hi and u["r2_cross_half"] >= 0
    assert spearman([0, 0, 0, 1, 1, 2], [0, 0, 0, 1, 1, 2]) == pytest.approx(1.0)


def test_milestone1_report_on_null_patients():
    from eegtda.pilot.export import mask

    rng = np.random.default_rng(3)
    ps = [_patient(rng, i, n_surr=30) for i in range(24)]
    rep = analyse(ps, RULES)
    assert rep["n_population"] == 24 and set(rep["readouts"]) == set(READOUTS)
    assert abs(rep["measurable"]["excess"]) < 0.25 and rep["passing"] == []
    for c in CANDIDATES:
        v = rep["readouts"][c]
        assert not v["pass"] and v["share_above_null"] < 0.3
        if not v["gates"]["reliable"]:  # noise cannot count as non-redundant
            assert v["gates"]["unique"] == "not assessed"
    assert len(rep["profile"]["recorded_min"]) == 3 and "spectrum" in rep["profile"]
    assert rep["parts"] == {"coupling": False, "signal": False} and rep["signal"]["n"] == 24
    json.dumps(mask(rep), default=float)
    assert "note" in analyse(ps[:10], RULES)["profile"]  # too few patients for percentiles


def test_longest_minutes_rule():
    tab = {f"{m}_min": {"n": n} for m, n in ((6, 100), (8, 100), (10, 97), (12, 95), (14, 80), (16, 60), (20, 20))}
    assert longest_minutes(tab, 8, 0.95) == 12 and longest_minutes(tab, 8, 0.99) == 8


def test_failures_are_isolated_and_counted(cfg_pilot):
    from eegtda.paths import Paths
    from eegtda.pipeline import _safe_one, get_stage, report_failures

    st = get_stage(3)
    r = _safe_one(st, cfg_pilot, "NO_SUCH_PATIENT")  # Stage 2 output missing -> caught
    assert r is not None and r[1] == "FileNotFoundError"
    report_failures(cfg_pilot, st, [r], 2)
    f = Paths.from_config(cfg_pilot).results / "failures" / "stage3.json"
    assert json.loads(f.read_text())[0]["error"] == "FileNotFoundError"
    with pytest.raises(RuntimeError):
        report_failures(cfg_pilot, st, [r], 1)


def test_report_command_end_to_end(cfg_pilot, tmp_path, monkeypatch, capsys):
    import eegtda.milestone1 as m
    from eegtda.paths import Paths

    f = Paths.from_config(cfg_pilot).windows("P0")
    f.parent.mkdir(parents=True, exist_ok=True)
    band = next(iter(cfg_pilot.connectivity.bands_hz))
    _table(range(12)).rename(columns={"usable_b": f"usable_{band}"}).to_parquet(f)
    rng = np.random.default_rng(4)
    ps = [_patient(rng, i, n_surr=20) for i in range(6)]
    monkeypatch.setattr(m.Config, "load", staticmethod(lambda *a, **k: cfg_pilot))
    monkeypatch.setattr(m, "load_patient_ids", lambda *a: ["P0", "P1"])
    monkeypatch.setattr(m, "load", lambda *a: ps)
    assert m.main(["--rules", "configs/m1_rules.yaml", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "entropy" in out and "signal (Rips" in out and "beyond cliques" in out and "verdict per part" in out
    assert "longest_avg" in out and "reported only" in out and "8 min <5" in out
    rep = json.loads((tmp_path / "m1_report_pilot.json").read_text())
    assert rep["minutes"]["8_min"]["n"] == "<5" and rep["rules_version"] == 4


def test_uniqueness_survives_outliers_and_constant_comparators():
    rng = np.random.default_rng(5)
    f = rng.normal(size=(250, 4))
    x = np.exp(1.5 * (np.repeat(f, 5, axis=1) + 0.3 * rng.normal(size=(250, 20))))  # heavy tails
    x[:, 0] = 0.1  # constant, with a rounding-size SD
    h = f.sum(axis=1)[:, None] + rng.normal(size=(250, 2))  # fully explained by the four factors
    y = h.mean(axis=1)
    assert uniqueness(y, h, x, np.stack([x, x]), reliability(h))["unique"] < 0.25
