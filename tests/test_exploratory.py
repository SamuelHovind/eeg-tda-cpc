"""The two exploratory tests, and the checks and counts made at the end of part 1."""

import json

import numpy as np
import pandas as pd
import pytest

from eegtda import checks, cpc_test, exploratory
from eegtda import milestone1 as m
from eegtda.cohort import metadata
from eegtda.export import mask
from eegtda.topology import one_electrode
from eegtda.topology.graph_topology import N_EDGES
from eegtda.utils.outcome_guard import outcome_blind

from .cohort import cohort, use
from .test_rules import QUICK, RULES, quick, small_trees  # noqa: F401


def with_own(ps, cpc, name, strength, rng):
    """Give one measure information about CPC that no ordinary measure has."""
    k, z = m.MEASURES[name], (cpc.to_numpy() - 3) / 1.5
    for i, p in enumerate(ps):
        p[k] = strength * z[i] + rng.normal()
        p[f"{k}_half"] = p[k] + 0.4 * rng.normal(size=2)


@pytest.mark.parametrize("strength", [0.9, 0.0])
def test_they_find_what_is_there_and_leave_the_study_alone(quick, strength):  # noqa: F811
    ps, cpc = cohort(260, seed=3)
    with_own(ps, cpc, "signal_longest_10s", strength, np.random.default_rng(1))
    for p in ps:
        p["e1_longest_10s_limit"] = 0.1
    use(quick, ps, cpc)
    with outcome_blind():
        m1 = m.analyse(m.load(quick, metadata.eligible_ids(quick)), RULES)
    e = m1["exploratory"]
    assert set(e) == {"delta", "signal_10s"} and e["delta"]["other_measures"] == "42 measures" and e["signal_10s"]["other_measures"] == "51 measures"
    assert not set(exploratory.TESTS.values()) & set(m1["goes_on"])
    go = tuple(k for k, v in e.items() if v["goes_on"])
    plain, rep = (cpc_test.run(quick, QUICK, m1["goes_on"], g) for g in ((), go))
    x = rep.pop("exploratory")
    assert plain.pop("exploratory") == {} and json.dumps(plain, default=float) == json.dumps(rep, default=float)
    assert set(x) == set(go) and "signal_10s" in go and x["signal_10s"]["shown"] is (strength > 0)
    assert all(v["p_corrected"] >= v["p"] for v in x.values())
    text = "\n".join(cpc_test.table(mask(json.loads(json.dumps({**rep, "exploratory": x}, default=float))), m1))
    assert "EXPLORATORY TESTS beside" in text and ("MAY ADD" in text) is (strength > 0) and "patient-0" not in text
    assert "left after 42 other measures" in "\n".join(m.table(mask(json.loads(json.dumps(m1, default=float)))))


def test_no_test_without_enough_patients_or_repeatability(quick):  # noqa: F811
    ps, cpc = cohort(150)
    rng = np.random.default_rng(0)
    for p in ps:
        p["m1_delta_longest_avg_half"] = rng.normal(size=2)
    use(quick, ps, cpc)
    pop = m.population(m.load(quick, metadata.eligible_ids(quick)), RULES)
    e = exploratory.blind(pop, RULES)
    assert not e["delta"]["goes_on"] and "not repeatable" in e["delta"]["decision"]
    assert "too few" in exploratory.blind(pop[:60], RULES)["signal_10s"]["decision"]
    assert "not repeatable" in "\n".join(exploratory.table({}, e))


def test_holm():
    assert exploratory.holm({"a": 0.04, "b": 0.03}) == {"b": 0.06, "a": 0.06} and exploratory.holm({"a": 0.04}) == {"a": 0.04}


def test_ten_second_pieces_see_slow_rhythms_and_need_a_minute():
    rng, t = np.random.default_rng(0), np.arange(1280) / 128
    x = 0.4 * rng.normal(size=(14, 19, 1280)) + np.sin(2 * np.pi * 1.2 * t + rng.uniform(0, 6, (14, 1, 1)))
    conn = {"dl_x10": x.astype(np.float16), "dl_half10": np.repeat([0, 1], 7)}
    out = one_electrode.long_readouts(conn, np.random.default_rng(1), n_points=60, n_segments=3)
    assert out["e1_longest_10s_half"].shape == (2,) and out["e1_longest_10s"] == pytest.approx(out["e1_longest_10s_half"].mean())
    few = one_electrode.long_readouts({"dl_x10": x[:12], "dl_half10": np.repeat([0, 1], [7, 5])}, rng)
    assert np.isnan(few["e1_longest_10s"]) and np.isnan(few["e1_longest_10s_half"]).all() and one_electrode.long_readouts({}, rng) == {}


def test_a_short_flat_moment_is_not_suppression_when_it_must_last_a_second(cfg):
    fs, t = 128, np.arange(640) / 128
    b = np.tile(40 * np.sin(2 * np.pi * 6 * t), (18, 1))
    b[:, 100:200] = 0  # 0.8 s
    assert checks.flat_share(b, fs, 0.0, cfg) > 0.1 and checks.flat_share(b, fs, 0.5, cfg) == 0
    assert checks.flat_share(0 * b, fs, 0.5, cfg) == 1


def test_direction_of_the_lag():
    z = np.full(N_EDGES, 0.2)
    p = {"pn_ta_z": z, "pn_ta_halves": np.stack([z, z]), "pn_ta_half_surrogates": np.zeros((2, 40, N_EDGES)), "pn_ta_windows": np.full((8, N_EDGES), 0.2)}
    s = np.random.default_rng(0).normal(size=N_EDGES)
    assert checks.steady({**p, "pn_ta_signed_halves": np.stack([s, s])}) == (pytest.approx(1), 1.0)
    assert checks.steady({**p, "pn_ta_signed_halves": np.stack([s, -s])})[1] == 0.0
    assert checks.steady({**p, "pn_ta_z": 0 * z, "pn_ta_halves": np.zeros((2, N_EDGES)), "pn_ta_windows": np.zeros((8, N_EDGES)),
                          "pn_ta_signed_halves": np.stack([s, s])}) == (None, None)  # fmt: skip


def test_stretches_and_rounding():
    t = pd.DataFrame({"window_id": range(30), "recording_id": "a", "usable": True, "start_s": np.arange(30) * 60.0, "stop_s": np.arange(1, 31) * 60.0,
                      "days_from_arrest": 1.0, "file_order": 0})  # fmt: skip
    assert [checks.stretches(t, n) for n in (8, 10, 15, 20)] == [3, 3, 2, 1]
    t.loc[3:12, "usable"] = False
    assert [checks.stretches(t, n) for n in (8, 10, 20)] == [2, 2, 1]
    assert [checks.rounded(n) for n in (0, 3, 5, 7, 8, 407)] == ["0", "<5", "5", "5", "10", "405"]
