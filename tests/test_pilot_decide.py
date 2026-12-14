"""pilot/decide.py: the pre-registered rules on synthetic pilot reports with known answers."""

import copy

import pytest
import yaml

from eegtda.pilot import decide as dec
from eegtda.topology.candidates import AGGREGATIONS, CANDIDATE_RANKINGS, NULLS, READOUTS

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
RULES_FILE = yaml.safe_load((ROOT / "configs" / "pilot_rules.yaml").read_text())
# the gate logic before 2026-12-14 (own null preferred, surrogate null only if it fails); the
# committed rules make the shared-sign surrogate null primary (test_surrogate_null_is_primary)
RULES = copy.deepcopy(RULES_FILE)
RULES["calibration"]["primary_null"] = "either"


def _rate(r, n=1000):
    return {"rate": r, "n": n}


def report(**kw) -> dict:
    """A complete pilot report where every candidate is calibrated, mediocre and has no loops.
    Keyword overrides: see the tests."""
    rel, red, loops, cal, planted = {}, {}, {}, {}, {}
    for tag in CANDIDATE_RANKINGS:
        for agg in AGGREGATIONS:
            cal[f"{tag}_{agg}"] = {"false_positive_rate": _rate(0.05), "auc_excess": {"mean": 0.0}}
            for null in NULLS:
                planted[f"{tag}_{null}_{agg}"] = {"strengths_sd": {"4": {"detection": _rate(0.3)}}}
        for null in NULLS:
            loops[f"{tag}_{null}"] = {a: {"share_with_bar": _rate(0.06)} for a in AGGREGATIONS}
            for agg in AGGREGATIONS:
                for r in READOUTS:
                    k = f"cand_{tag}_{null}_{agg}_{r}"
                    rel[k] = {
                        "reliability": 0.3,
                        "reliability_noise_adjusted": 0.25,
                        "between_patient_sd": 1.0,
                    }
                    red[k] = {"unique_vs_all": 0.05}
    rep = {
        "electrode_strength": {
            "node_r2": {"median": 0.2},
            "node_r2_chance": 0.106,
            "spearman_node_sd_vs_auc_raw": -0.88,
        },  # fmt: skip
        "geometry": {"distance_r2_beyond_electrodes": {"q50": 0.017}, "chance": 0.0197},
        "background_rule": {
            "available": True,
            "rules": {
                r: {
                    "low_amplitude_windows_called_suppressed": _rate(s, 300),
                    "active_windows_called_continuous": _rate(c, 300),
                }
                for r, (s, c) in {
                    "all": (0.1, 1.0),
                    "75pct": (0.9, 0.97),
                    "median": (0.97, 0.7),
                }.items()
            },
        },  # fmt: skip
        "signal_vs_surrogates": {
            "available": True,
            "n_patients": 95,
            "margin": 0.025,
            "excess_share": 0.4,
            "share_coupled": _rate(0.45),
            "share_mirror": _rate(0.05),
        },
        "null_calibration": {
            "own_null_with_surrogates_as_data": cal,
            "surrogate_lower_tail": {"pooled": 0.05},
        },
        "reliability": {"candidates": rel},
        "redundancy": {"candidates": red},
        "loop_presence": {"candidates": loops},
        "planted_loops": {"candidates": planted},
    }
    for path, value in kw.items():
        node = rep
        *head, last = path.split("__")
        for h in head:
            node = node[h]
        node[last] = value
    return rep


def good(rep, key, rel=0.7, adj=0.6, unique=0.3):
    c = copy.deepcopy(rep)
    c["reliability"]["candidates"][key].update(reliability=rel, reliability_noise_adjusted=adj)
    c["redundancy"]["candidates"][key]["unique_vs_all"] = unique
    return c


def test_red_when_there_is_no_coupling_to_measure(cfg_pilot):
    rep = good(report(signal_vs_surrogates__excess_share=0.02), "cand_noderes_own_win_auc")
    res = dec.decide(rep, RULES, cfg_pilot)
    assert res["verdict"] == "RED" and "no measurable lagged coupling" in res["reason"]
    assert "edge_ranking" not in res["proposals"]
    assert res["proposals"]["aim2_mode"]["value"] == "descriptive" and res["chosen"] is None


def test_green_area_readout_when_there_are_no_loops(cfg_pilot):
    rep = good(report(), "cand_noderes_own_win_auc")
    rep = good(rep, "cand_residperm_own_win_auc", rel=0.6, adj=0.5, unique=0.2)
    res = dec.decide(rep, RULES, cfg_pilot)
    p = res["proposals"]
    assert res["verdict"] == "GREEN" and p["aim2_mode"]["value"] == "confirmatory"
    assert res["chosen"] == "cand_noderes_own_win_auc"
    assert (p["edge_ranking"]["value"], p["topology_null"]["value"], p["topology_aggregation"]["value"],
            p["primary_readout"]["value"]) == ("node_residual", "own", "window_mean", "auc_excess")  # fmt: skip
    assert p["residual_terms"]["value"] == "node"  # geometry 0.9 x chance: no distance term
    assert p["edge_ranking"]["lock_command"].startswith(
        "eegtda decisions lock edge_ranking node_residual --rationale"
    )


def test_bars_need_loops_and_sensitivity(cfg_pilot):
    key = "cand_residperm_own_static_bars"
    rep = good(good(report(), key), "cand_noderes_own_win_auc")
    # reliable bars but no loops beyond the false rate: the area readout wins
    assert (
        dec.decide(rep, RULES, cfg_pilot)["proposals"]["primary_readout"]["value"] == "auc_excess"
    )
    rep["loop_presence"]["candidates"]["residperm_own"]["static"]["share_with_bar"] = _rate(0.2, 95)
    t = {x["key"]: x for x in dec.decide(rep, RULES, cfg_pilot)["trace"]}
    assert t[key]["failed"] == "sensitivity"  # loops present, but a planted ring is found 30 %
    rep["planted_loops"]["candidates"]["residperm_own_static"]["strengths_sd"]["4"]["detection"] = (
        _rate(0.9)
    )
    p = dec.decide(rep, RULES, cfg_pilot)["proposals"]
    assert (p["primary_readout"]["value"], p["edge_ranking"]["value"], p["topology_aggregation"]["value"]) == (
        "n_bars_above_null", "residual_perm", "patient_mean")  # fmt: skip


def test_raw_ranking_only_without_electrode_structure(cfg_pilot):
    rep = good(
        report(), "cand_raw_own_win_auc", rel=0.9, adj=0.9, unique=0.8
    )  # most reliable of all
    t = {x["key"]: x for x in dec.decide(rep, RULES, cfg_pilot)["trace"]}
    assert t["cand_raw_own_win_auc"]["failed"] == "ranking"
    rep["electrode_strength"] = {"node_r2": {"median": 0.11}, "node_r2_chance": 0.106,
                                 "spearman_node_sd_vs_auc_raw": -0.1}  # fmt: skip
    assert dec.decide(rep, RULES, cfg_pilot)["proposals"]["edge_ranking"]["value"] == "raw"


def test_distance_term_follows_geometry(cfg_pilot):
    rep = good(good(report(), "cand_noderes_own_win_auc"), "cand_noderes_dist_own_win_auc")
    assert dec.decide(rep, RULES, cfg_pilot)["proposals"]["residual_terms"]["value"] == "node"
    rep["geometry"]["distance_r2_beyond_electrodes"]["q50"] = 0.08  # 4 x chance
    t = {x["key"]: x for x in dec.decide(rep, RULES, cfg_pilot)["trace"]}
    assert t["cand_noderes_own_win_auc"]["failed"] == "ranking"
    assert (
        dec.decide(rep, RULES, cfg_pilot)["proposals"]["residual_terms"]["value"] == "node_distance"
    )


def test_calibration_gate_and_the_surrogate_null(cfg_pilot):
    key = "cand_noderes_own_static_auc"
    rep = good(report(), key)
    rep["null_calibration"]["own_null_with_surrogates_as_data"]["noderes_static"]["auc_excess"][
        "mean"
    ] = -0.5
    t = {x["key"]: x for x in dec.decide(rep, RULES, cfg_pilot)["trace"]}
    assert t[key]["failed"] == "calibration"  # area biased by 0.5 between-patient SD on surrogates
    surr = "cand_noderes_surr_static_auc"
    rep = good(rep, surr)
    assert dec.decide(rep, RULES, cfg_pilot)["proposals"]["topology_null"]["value"] == "surrogate"
    rep["null_calibration"]["surrogate_lower_tail"]["pooled"] = (
        0.2  # surrogates narrower than the noise
    )
    assert dec.decide(rep, RULES, cfg_pilot)["verdict"] == "AMBER"
    ok = good(report(), surr)  # the own null is fine: the surrogate null is not needed
    assert {x["key"]: x for x in dec.decide(ok, RULES, cfg_pilot)["trace"]}[surr][
        "failed"
    ] == "own null preferred"


def test_signal_gate_needs_enough_patients(cfg_pilot):
    rep = good(report(signal_vs_surrogates__n_patients=4), "cand_noderes_own_win_auc")
    res = dec.decide(rep, RULES, cfg_pilot)
    assert res["signal"]["measurable"] is None and res["verdict"] == "GREEN"  # not judged, not RED


def test_amber_then_red_when_nothing_is_reliable(cfg_pilot):
    res = dec.decide(report(), RULES, cfg_pilot)
    assert res["verdict"] == "AMBER" and res["proposals"]["analysis_minutes"]["value"] == 16
    amended = cfg_pilot.__class__.__new__(cfg_pilot.__class__)
    amended.__dict__.update(cfg_pilot.__dict__)
    object.__setattr__(amended, "decisions", cfg_pilot.decisions.override(analysis_minutes=16))
    res = dec.decide(report(), RULES, amended)
    assert res["verdict"] == "RED" and "already been used" in res["reason"]


def test_background_rule(cfg_pilot):
    p = dec.decide(report(), RULES, cfg_pilot)["proposals"]["background_channel_rule"]
    assert (p["value"], p["basis"]) == (
        "75pct",
        "evidence",
    )  # 'all' misses suppression, median too eager
    rep = report()
    for v in rep["background_rule"]["rules"].values():
        v["low_amplitude_windows_called_suppressed"]["n"] = 10
    p = dec.decide(rep, RULES, cfg_pilot)["proposals"]["background_channel_rule"]
    assert p["basis"] == "insufficient" and p["value"] == cfg_pilot.decisions.get(
        "background_channel_rule"
    )


def test_run_writes_proposals_with_hashes(cfg_pilot, tmp_path):
    import dataclasses
    import json

    from eegtda.paths import Paths

    c = dataclasses.replace(cfg_pilot, root=tmp_path)
    out = Paths.from_config(c).pilot_dir
    out.mkdir(parents=True)
    (out / "pilot_report.json").write_text(json.dumps(good(report(), "cand_noderes_surr_win_auc")))
    rules = tmp_path / "rules.yaml"
    rules.write_text((ROOT / "configs" / "pilot_rules.yaml").read_text())
    dec.run(c, rules)
    prop = yaml.safe_load((out / "proposed_locks.yaml").read_text())
    assert (
        prop["verdict"] == "GREEN"
        and len(prop["rules_sha256"]) == 64
        and len(prop["pilot_report_sha256"]) == 64
    )
    trace = json.loads((out / "decide_trace.json").read_text())
    assert len(trace["trace"]) == len(CANDIDATE_RANKINGS) * len(NULLS) * len(AGGREGATIONS) * len(
        READOUTS
    )


def test_binomial_tail():
    assert dec.binom_sf(0, 10, 0.5) == pytest.approx(1.0)
    assert dec.binom_sf(10, 10, 0.5) == pytest.approx(0.5**10)


def test_surrogate_null_is_primary(cfg_pilot):
    """Committed rules (2026-12-14): own-null candidates are not chosen; the shared-sign surrogate
    null needs only the lower-tail check."""
    rep = good(good(report(), "cand_noderes_own_win_auc", unique=0.5), "cand_noderes_surr_win_auc")
    res = dec.decide(rep, RULES_FILE, cfg_pilot)
    t = {x["key"]: x for x in res["trace"]}
    assert t["cand_noderes_own_win_auc"]["failed"] == "surrogate null preferred"
    assert res["chosen"] == "cand_noderes_surr_win_auc"
    assert res["proposals"]["topology_null"]["value"] == "surrogate"
    rep["null_calibration"]["surrogate_lower_tail"]["pooled"] = 0.2
    t = {x["key"]: x for x in dec.decide(rep, RULES_FILE, cfg_pilot)["trace"]}
    assert t["cand_noderes_surr_win_auc"]["failed"] == "calibration"


def test_matching_target_from_pilot_reliability(cfg_pilot):
    rep = good(report(), "cand_noderes_surr_win_auc")
    assert "matching_reliability_target" not in dec.decide(rep, RULES_FILE, cfg_pilot)["proposals"]
    rep["signal_quality"] = {"edge_reliability_non_suppressed": {"n": 60, "q25": 0.8234}}
    p = dec.decide(rep, RULES_FILE, cfg_pilot)["proposals"]["matching_reliability_target"]
    assert p["value"] == 0.823 and p["lock_command"].startswith(
        "eegtda decisions lock matching_reliability_target 0.823"
    )
