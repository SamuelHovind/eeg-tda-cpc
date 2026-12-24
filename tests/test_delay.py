"""Delay-embedding loops (topology/delay.py, topology/rips_betti.py): part 2 of Milestone 1."""

import numpy as np
import pytest

from eegtda.benchmarks.signal_measures import SPATIAL_MEASURES, spatial_measures
from eegtda.milestone1 import COMPARATORS, best_r2, signal_part
from eegtda.pilot.redundancy import cv_r2
from eegtda.topology import delay, one_electrode
from eegtda.topology.rips_betti import betti1
from eegtda.topology.vectors import image, landscapes

FS, T = 128, 640


def _adj(n, edges):
    a = np.zeros((n, n), dtype=bool)
    for i, j in edges:
        a[i, j] = a[j, i] = True
    return a


def test_betti1_of_known_complexes():
    square = [(0, 1), (1, 2), (2, 3), (3, 0)]
    assert betti1(_adj(4, square)) == 1 and betti1(_adj(4, [*square, (0, 2)])) == 0
    assert betti1(_adj(3, [(0, 1), (1, 2), (0, 2)])) == 0 and betti1(_adj(5, [])) == 0
    assert betti1(_adj(7, [*square, (3, 4), (4, 5), (5, 6), (6, 3)])) == 2
    octahedron = [(i, j) for i in range(6) for j in range(i + 1, 6) if i // 2 != j // 2]
    assert betti1(_adj(6, octahedron)) == 0  # a sphere: beta2 = 1, no loop


def test_betti1_equals_ripser():
    ripser = pytest.importorskip("ripser").ripser
    rng = np.random.default_rng(0)
    for k, dim in enumerate([2, 3, 5, 21] * 4):
        x = rng.normal(size=(90, dim))
        d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
        eps = np.quantile(d[np.triu_indices(90, 1)], [0.05, 0.1, 0.2, 0.3][k % 3])
        dgm = ripser(d, distance_matrix=True, maxdim=1, thresh=eps)["dgms"][1]
        assert betti1(d <= eps) == int(np.isinf(dgm[:, 1]).sum())


def _summaries(x):
    seg = delay.standardise(x)
    t = delay.embedding_delay(seg)
    v = np.mean([delay.summarise(delay.distances(s, t, 7, 300), 0.10) for s in seg], axis=0)
    return dict(zip(delay.SUMMARIES, v)), v[len(delay.SUMMARIES) :]


def test_known_signals_give_the_expected_loops():
    rng = np.random.default_rng(1)
    t = np.arange(6 * T) / FS
    ph = rng.uniform(0, 6, (2, 3, 1))
    one = np.sin(2 * np.pi * 8 * t + ph[0])
    two = one + np.sin(2 * np.pi * 5.03 * t + ph[1])
    cut = lambda x: (x + 0.1 * rng.normal(size=x.shape)).reshape(3, 6, T).swapaxes(0, 1)  # noqa: E731
    noise = rng.normal(size=(6, 3, T))
    (a, ca), (b, _), (n, cn) = (_summaries(x) for x in (cut(one), cut(two), noise))
    assert a["level10"] == 1 and b["level10"] == 2 and n["level10"] > 6
    assert a["longest"] > 0.8 > 3 * n["longest"]  # one steady rhythm: one long bar
    assert n["entropy"] > a["entropy"] + 0.5  # noise: many similar bars
    assert ca[4:12].tolist() == [1] * 8 and cn.max() > 5
    d = delay.distances(delay.standardise(noise)[0], 1, 7, 300)
    cut_at = np.quantile(d[np.triu_indices(300, 1)], 0.10)
    assert delay.summarise(d, 0.10)[delay.SUMMARIES.index("level10")] == betti1(d <= cut_at)
    again = _summaries(5 * noise)[0]
    assert all(again[k] == pytest.approx(n[k]) for k in n)  # amplitude does not matter


def test_summaries_follow_their_definitions_and_no_loops_give_zero():
    a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    x = np.vstack([np.c_[np.cos(a), np.sin(a)], np.c_[2 * np.cos(a) + 9, 2 * np.sin(a)]])
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    med = np.median(d[np.triu_indices(24, 1)])
    b = delay.bars(d) / med
    bar = b[:, 1] - b[:, 0]
    assert len(bar) == 2 and bar.max() == pytest.approx(2 * bar.min())  # two circles, one twice as big
    v = dict(zip(delay.SUMMARIES, delay.summarise(d, 0.10)))
    p = np.array([1, 2]) / 3
    assert v["longest"] == pytest.approx(bar.max()) and v["total"] == pytest.approx(bar.sum())
    assert v["entropy"] == pytest.approx(-(p * np.log(p)).sum())
    r = np.linspace(0, 3, 30001)  # total = area under the Betti-1 curve
    betti = ((b[:, :1] <= r) & (b[:, 1:] > r)).sum(axis=0)
    assert v["total"] == pytest.approx(betti.sum() * (r[1] - r[0]), rel=1e-3)
    line = np.abs(np.subtract.outer(np.arange(9.0), np.arange(9.0)))
    assert not delay.summarise(line, 0.10).any()


def test_betti0_is_the_mean_component_bar():
    ripser = pytest.importorskip("ripser").ripser
    rng = np.random.default_rng(9)
    x = rng.normal(size=(8, 3, T))
    v = delay.betti0({"dl_x": x, "dl_half": np.repeat([0, 1], 4)}, min_segments=4)["dl_betti0"]
    want = []
    for i in range(2):
        seg = delay.standardise(x[4 * i : 4 * i + 4])
        for w in seg:
            d = delay.distances(w, delay.embedding_delay(seg), 7, 300)
            h0 = ripser(d, maxdim=0, distance_matrix=True)["dgms"][0][:, 1]
            want.append(h0[np.isfinite(h0)].sum() / 299 / np.median(d[np.triu_indices(300, 1)]))
    assert v == pytest.approx(np.mean(want), rel=1e-4)


def test_surrogate_keeps_values_spectrum_and_cross_spectrum():
    rng = np.random.default_rng(2)
    f = np.fft.rfftfreq(T, 1 / FS)
    bands = [(f >= a) & (f < b) for a, b in ((0.5, 4), (4, 13), (13, 45))]
    for _ in range(5):
        x = np.fft.irfft(np.fft.rfft(rng.normal(size=(3, T))) / np.sqrt(np.maximum(f, 0.5)), T)
        x[1] += np.roll(x[0], 4)  # a lagged copy: the lag must survive
        y = delay.surrogate(x, rng)
        assert np.allclose(np.sort(x, 1), np.sort(y, 1)) and abs(np.corrcoef(x[0], y[0])[0, 1]) < 0.7
        fx, fy = np.fft.rfft(x, axis=1), np.fft.rfft(y, axis=1)
        for m in bands:
            px, py = ((np.abs(v[:, m]) ** 2).sum(axis=1) for v in (fx, fy))
            assert np.allclose(px, py, rtol=0.15)
            cx, cy = ((v[0, m] * np.conj(v[1, m])).sum() for v in (fx, fy))
            assert abs(cx - cy) < 0.2 * np.sqrt(px[0] * px[1])


def test_only_fully_clean_segments_are_used():
    x = np.arange(3 * 60 * FS, dtype=float).reshape(3, -1)
    starts = np.arange(59) * FS  # 2 s sub-epochs, 50 % overlap
    clean = np.ones(59, dtype=bool)
    assert delay.clean_segments(x, clean, starts, 2 * FS, T).shape == (12, 3, T)
    clean[7] = False  # 7-9 s: touches only the second segment (5-10 s)
    s = delay.clean_segments(x, clean, starts, 2 * FS, T)
    assert len(s) == 11 and s[1, 0, 0] == 10 * FS
    clean[4] = False  # 4-6 s: the first two
    assert len(delay.clean_segments(x, clean, starts, 2 * FS, T)) == 10


def _conn(x):
    return {"dl_x": x, "dl_half": np.repeat([0, 1], len(x) // 2)}


def test_all_electrodes_in_one_cloud_and_too_few_segments():
    x = np.random.default_rng(3).normal(size=(8, 3, T))
    r = delay.patient_readouts(_conn(x), min_segments=4)
    assert r["dl_n_half"].tolist() == [4, 4] and r["dl_curve"].shape == delay.CURVE.shape
    for c in delay.SUMMARIES:
        assert r[f"dl_{c}"] == pytest.approx(r[f"dl_{c}_half"].mean())
    # the halves share nothing: changing one leaves the other as it was
    y = x.copy()
    y[4:] = np.cumsum(y[4:], axis=2)
    r2 = delay.patient_readouts(_conn(y), min_segments=4)
    assert r2["dl_total_half"][0] == r["dl_total_half"][0] and r2["dl_total_half"][1] != r["dl_total_half"][1]
    r3 = delay.patient_readouts(_conn(x), min_segments=5)
    assert np.isnan(r3["dl_total"]) and np.isnan(r3["dl_total_half"]).all()
    assert delay.patient_readouts({}) == {}


def test_one_electrode_minus_surrogates():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(12, 3, T)).astype(np.float16)
    kw = {"n_segments": 4, "n_surrogates": 1, "min_segments": 6}
    r = one_electrode.patient_readouts(_conn(x), np.random.default_rng(0), **kw)
    assert r["e1_n_half"].tolist() == [4, 4] and r["e1_delay_half"].shape == (2, 3)
    assert r["e1_vec"].shape == r["e1_vec_surr"].shape == (one_electrode.N_VECTOR,)
    for c in one_electrode.NAMES:
        assert r[f"e1_{c}"] == pytest.approx(r[f"e1_{c}_raw"] - r[f"e1_{c}_surr"])
        assert r[f"e1_{c}"] == pytest.approx(r[f"e1_{c}_half"].mean())
    for c in one_electrode.MEASURES:
        assert one_electrode.key(c) in {**r, **delay.patient_readouts(_conn(x), min_segments=6)}
    # each electrode on its own: the value is the mean over single-electrode runs of the raw measure
    alone = [one_electrode.patient_readouts(_conn(x[:, [e]]), rng, **kw)["e1_total_raw"] for e in range(3)]
    assert r["e1_total_raw"] == pytest.approx(np.mean(alone), rel=1e-6)
    few = one_electrode.patient_readouts(_conn(x), rng, **{**kw, "min_segments": 7})
    assert np.isnan(few["e1_total"]) and np.isnan(few["e1_vec"]).all() and one_electrode.patient_readouts({}, rng) == {}


def _power_law(rng, slope, shape):
    f = np.fft.rfftfreq(16 * T, 1 / FS)  # cut from a longer signal: real segments do not join up
    amp = np.where((f >= 0.5) & (f <= 45), np.maximum(f, 0.5) ** (-slope / 2), 0)
    x = np.fft.irfft(np.fft.rfft(rng.normal(size=(*shape, 16 * T)), axis=-1) * amp, axis=-1)[..., :T]
    return x / x.std()


@pytest.mark.parametrize("slope", [1, 2, 3])
def test_a_linear_signal_equals_its_surrogates(slope):
    x = _power_law(np.random.default_rng(slope), slope, (24, 4))
    r = one_electrode.patient_readouts(_conn(x), np.random.default_rng(1), n_segments=12, n_surrogates=2)
    assert abs(r["e1_total"]) < 0.08 * r["e1_total_raw"] and abs(r["e1_number"]) < 0.08 * r["e1_number_raw"]
    assert abs(r["e1_entropy"]) < 0.08


def test_bursts_differ_from_their_surrogates():
    x = _power_law(np.random.default_rng(5), 1, (24, 2))
    y = x * (0.05 + (np.arange(T) % 320 < 100))
    a, b = (one_electrode.patient_readouts(_conn(v), np.random.default_rng(1), n_segments=12) for v in (x, y))
    assert abs(b["e1_number"]) > 5 * abs(a["e1_number"])


def test_end_match_joins_the_ends():
    t = np.arange(T) / FS
    x = np.sin(2 * np.pi * 0.7 * t)  # 3.5 cycles in 5 s: end and start do not join
    y = one_electrode.end_match(x, 128)
    step = np.abs(np.diff(x)).max()
    assert T - 128 <= y.size < T and abs(y[0] - y[-1]) < 2 * step
    assert np.isin(y, x).all() and one_electrode.end_match(np.zeros(T), 128).size == T


def test_landscapes_and_image():
    b, g = np.array([[0.0, 2.0], [1.0, 2.0]]), np.linspace(0, 2, 201)
    v = landscapes(b, g).reshape(3, -1)
    assert v[0].max() == pytest.approx(1) and v[1].max() == pytest.approx(0.5) and not v[2].any()
    assert v.sum() * 0.01 == pytest.approx((4 + 1) / 4, rel=1e-3)  # area = sum of length^2 / 4
    im = image(np.array([[0.5, 0.9]]), np.linspace(0, 1, 11), np.linspace(0, 1, 11)).reshape(11, 11)
    assert np.unravel_index(im.argmax(), im.shape) == (5, 4) and im.max() == pytest.approx(0.4)
    assert not image(np.empty((0, 2)), g, g).any() and not landscapes(np.empty((0, 2)), g).any()


def test_spatial_measures():
    rng = np.random.default_rng(4)
    t = np.arange(20 * T) / FS
    seg = lambda x: x.reshape(19, 20, T).swapaxes(0, 1)  # noqa: E731
    noise = rng.normal(size=(19, t.size))
    alike = np.repeat(noise[:1], 19, 0) + 0.1 * noise
    one = noise.copy()
    one[0] += 5 * np.sin(2 * np.pi * 10 * t)
    m = {k: dict(zip(SPATIAL_MEASURES, spatial_measures(seg(x), FS))) for k, x in (("noise", noise), ("alike", alike), ("one", one))}
    assert len(SPATIAL_MEASURES) == 28 and all(np.isfinite(list(v.values())).all() for v in m.values())
    assert m["alike"]["log_eigenvalue_1"] > np.log(0.9) > np.log(0.2) > m["noise"]["log_eigenvalue_1"]
    assert m["alike"]["mean_abs_correlation"] > 0.9 and m["alike"]["mean_coherence_4_13"] > 0.9
    assert m["one"]["spread_log_share_8_13"] > 5 * m["noise"]["spread_log_share_8_13"]
    assert spatial_measures(seg(noise), FS) == pytest.approx(spatial_measures(3 * seg(noise), FS))
    assert np.isnan(spatial_measures(np.empty((0, 19, T)), FS)).all()


def _cohort(rng, n, kind):
    own, loc = rng.normal(size=n), rng.normal(size=(n, 28))
    true = {"own": own, "spatial": loc[:, 0] + loc[:, 1], "noise": np.zeros(n)}[kind]
    out = []
    for i in range(n):
        h = true[i] + (1.0 if kind == "noise" else 0.3) * rng.normal(size=2)
        sig = {}
        for c in one_electrode.MEASURES:
            k = one_electrode.key(c)
            sig.update({k: h.mean(), f"{k}_half": h})
        for c in one_electrode.JUDGED:
            sig.update({f"e1_{c}_surr": h.mean() + 0.1 * rng.normal(), f"e1_{c}_surr_half": h + 0.1 * rng.normal(size=2)})
        out.append({**sig, "pn_suppression": 0.0, "e1_n_half": [20, 20], "e1_delay_half": np.full((2, 19), 5.0),
                    "dl_spatial": loc[i], "dl_spatial_halves": loc[i] + 0.1 * rng.normal(size=(2, 28)),
                    "m1_ta_longest_avg": rng.normal(), **{f"m1_ta_{k}": rng.normal() for k in ("total_avg", "entropy_avg")}})  # fmt: skip
    return out


def test_signal_verdict():
    rng, n, g = np.random.default_rng(5), 150, {"min_reliability": 0.5, "min_unique": 0.25}
    c = rng.normal(size=(n, len(COMPARATORS)))
    halves = np.stack([c, c])
    new, old, noise = (signal_part(_cohort(rng, n, k), c, halves, g) for k in ("own", "spatial", "noise"))
    assert new["pass"] and new["passing"] == list(one_electrode.JUDGED) and not old["pass"] and not noise["pass"]
    raw = new["measures"]["entropy_raw"]
    new, old, noise = (v["measures"]["entropy"] for v in (new, old, noise))
    assert new["unique"] > 0.7 and "pass" not in signal_part(_cohort(rng, 60, "own"), c[:60], halves[:, :60], g)["measures"]["all19_level10"]
    assert old["gates"] == {"reliable": True, "unique": False}  # the spatial list explains it ...
    assert old["unique_by_list"]["general"] > 0.7  # ... though the general list misses it
    assert noise["gates"]["unique"] == "not assessed"
    assert raw["linear_surrogate"]["explains"] > 0.8 and "pass" not in raw and "linear_surrogate" not in new
    few = _cohort(rng, 6, "own")
    few[0]["e1_total"] = np.nan
    assert signal_part(few, c[:6], halves[:, :6], g)["n_too_few_segments"] == 1


def test_a_curved_relation_to_an_ordinary_measure_is_not_unique():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(250, 20))
    y = x[:, 0] ** 2 + 0.2 * rng.normal(size=250)
    assert cv_r2(y, x) < 0.2 < 0.6 < best_r2(y, x)
    assert best_r2(rng.normal(size=250), x) < 0.05


def test_prediction_does_not_collapse_with_as_many_measures_as_patients():
    # before 2026-12-22 this gave R^2 of about -4, floored to 0 and read as "100 % unique"
    rng = np.random.default_rng(6)
    r2 = []
    for _ in range(5):
        f = rng.normal(size=(75, 6))
        x = f @ rng.normal(size=(6, 73)) + rng.normal(size=(75, 73))
        y = f @ rng.normal(size=6)
        r2.append(cv_r2(y / y.std() + 0.5 * rng.normal(size=75), x))
    assert np.mean(r2) > 0.4
