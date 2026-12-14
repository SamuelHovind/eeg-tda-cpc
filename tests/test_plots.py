"""Core plots (eegtda/plots) and the Stage 9 plot-data contract: every plot is written from valid
aggregate input, masked or missing parts are skipped or noted (never drawn as zero), and the
highlight / ranking choices follow the decision trace."""

import copy
import json

import pytest

from eegtda.pilot import export as ex
from eegtda.plots import pilot as pp
from eegtda.plots import stats as ps
from eegtda.plots.__main__ import main as plots_main
from eegtda.stats.plot_data import problems, validate

from .plot_fixtures import synthetic_excess_section, synthetic_plot_data

TAGS = ("raw", "noderes", "noderes_dist", "residperm", "residperm_dist")


def _rate(r, n=100):
    return {"rate": r, "ci_low": max(r - 0.02, 0), "ci_high": r + 0.02, "n": n}


def _pilot(chosen=None, verdict="RED"):
    """A small but complete pilot report + decision trace."""
    own = {f"{t}_{a}": {"false_positive_rate": _rate(0.05), "within_bradley_liberal": True,
                        "auc_excess": {"mean": 0.0, "se": 0.01, "n": 100}}
           for t in TAGS for a in ("win", "static")}  # fmt: skip
    loops = {f"{t}_{n}": {"win": {"share_with_bar": _rate(0.06)},
                          "static": {"share_with_bar": _rate(0.08)}}
             for t in TAGS for n in ("own", "surr")}  # fmt: skip
    strengths = {str(k): {"detection": _rate(min(0.15 * k, 1)), "unplanted": _rate(0.05)}
                 for k in (1, 2, 4, 6)}  # fmt: skip
    planted = {f"{t}_own_{a}": {"strengths_sd": strengths} for t in TAGS for a in ("win", "static")}
    section, ref = synthetic_excess_section(n=100)
    for k, v in ref.items():
        own[k]["excess_curve"] = v
    rep = {"n_with_topology": 100,
           "null_calibration": {"nominal": 0.05, "own_null_with_surrogates_as_data": own,
                                "surrogate_lower_tail": {"pooled": 0.05}},
           "loop_presence": {"candidates": loops},
           "planted_loops": {"strengths_sd": [1.0, 2.0, 4.0, 6.0], "candidates": planted},
           "excess_curves": section}  # fmt: skip
    trace = []
    for t in TAGS:
        for n in ("own", "surr"):
            for a in ("win", "static"):
                for r in ("auc", "maxpers", "bars"):
                    trace.append({"key": f"cand_{t}_{n}_{a}_{r}", "tag": t, "null": n, "agg": a,
                                  "readout": r, "reliability": 0.6,
                                  "reliability_noise_adjusted": 0.5, "unique_vs_all": 0.05,
                                  "false_positive_rate": 0.05,
                                  "failed": "ranking" if t == "raw" else "uniqueness"})  # fmt: skip
    for e in trace:
        if e["key"] == "cand_residperm_own_static_bars":
            e["failed"], e["unique_vs_all"] = "no loops", 0.4
    tr = {"verdict": verdict, "reason": "x", "chosen": chosen, "trace": trace,
          "proposals": {"residual_terms": {"value": "node"}}}  # fmt: skip
    return rep, tr


def _write(tmp_path, rep, tr):
    d = tmp_path / "export" / "pilot"
    d.mkdir(parents=True)
    (d / "pilot_report.json").write_text(json.dumps(rep))
    (d / "decide_trace.json").write_text(json.dumps(tr))
    return d


# ---- pilot -------------------------------------------------------------------------------------
def test_every_pilot_plot_is_written(tmp_path):
    d = _write(tmp_path, *_pilot())
    res = pp.draw_all(d, tmp_path / "out")
    assert res["skipped"] == {}
    stems = {p.stem for p in res["written"]}
    assert stems == set(pp.PLOTS)
    assert all(p.stat().st_size > 1000 for p in res["written"])
    assert {p.suffix for p in res["written"]} == {".png", ".pdf"}


def test_highlight_is_the_chosen_candidate_else_the_furthest_through_the_gates():
    rep, tr = _pilot()
    key, label = pp.highlight(tr)
    assert key == "cand_residperm_own_static_bars" and "no loops" in label
    tr["chosen"] = "cand_noderes_own_win_auc"
    assert pp.highlight(tr) == ("cand_noderes_own_win_auc", "chosen")
    tr2 = {"verdict": "GREEN", "reason": "chosen cand_residperm_own_win_bars", "trace": []}
    assert pp.highlight(tr2)[0] == "cand_residperm_own_win_bars"  # older traces without "chosen"


def test_shown_rankings_follow_the_residual_terms_decision():
    _, tr = _pilot()
    assert pp.shown_rankings(tr) == ("raw", "noderes", "residperm")
    tr["proposals"]["residual_terms"]["value"] = "node_distance"
    assert pp.shown_rankings(tr) == ("raw", "noderes_dist", "residperm_dist")


def test_old_export_without_excess_curves_skips_only_that_plot(tmp_path):
    rep, tr = _pilot()
    del rep["excess_curves"]
    res = pp.draw_all(_write(tmp_path, rep, tr), tmp_path / "out")
    assert set(res["skipped"]) == {"excess_curves"}
    assert "rerun Stage 7" in res["skipped"]["excess_curves"]


def test_masked_values_do_not_break_the_pilot_plots(tmp_path):
    rep, tr = _pilot()
    masked = ex.mask(json.loads(json.dumps(rep).replace('"n": 100', '"n": 3')))
    assert masked["excess_curves"]["candidates"]["noderes_own_win"]["mean"] is None
    for e in tr["trace"][:10]:
        e["unique_vs_all"] = None
    res = pp.draw_all(_write(tmp_path, masked, tr), tmp_path / "out")
    assert res["skipped"] == {}


def test_rules_file_overrides_the_defaults(tmp_path):
    f = tmp_path / "rules.yaml"
    f.write_text("reliability:\n  floor_noise_adjusted: 0.3\nversion: 2\n")
    r = pp.load_rules(f)
    assert r["reliability"] == {"floor": 0.5, "floor_noise_adjusted": 0.3}
    assert r["version"] == 2 and pp.load_rules(None)["loops"]["min_ratio_to_false_rate"] == 2.0


def test_candidate_map_needs_the_trace(tmp_path):
    rep, _ = _pilot()
    with pytest.raises(pp.MissingData):
        pp.candidate_map(rep, None, pp.load_rules(None), tmp_path)


# ---- Stage 9 -----------------------------------------------------------------------------------
def test_synthetic_plot_data_is_valid_and_every_stats_plot_is_written(tmp_path):
    d = synthetic_plot_data()
    assert problems(d) == []
    f = tmp_path / "plot_data.json"
    f.write_text(json.dumps(d))
    res = ps.draw_all(f, tmp_path / "out")
    assert res["skipped"] == {}
    assert {p.stem for p in res["written"]} == set(ps.PLOTS)


def test_plot_data_contract_rejects_wrong_shapes():
    d = synthetic_plot_data()
    bad = copy.deepcopy(d)
    bad["excess_curve_by_group"]["groups"]["CPC 3"]["mean"] = [0.0, 1.0]
    bad["roc"]["models"]["M1"]["tpr"] = [0.0]
    bad["readout_by_group"]["CPC 9"] = {}
    bad["analysis"] = "pilot"
    msg = " ".join(problems(bad))
    for part in ("length != grid", "length != fpr", "unknown group 'CPC 9'", "analysis must be"):
        assert part in msg
    with pytest.raises(ValueError):
        validate(bad)


def test_masked_group_and_missing_parts(tmp_path):
    d = synthetic_plot_data()
    d["readout_by_group"]["CPC 3"]["n"] = 3
    d["excess_curve_by_group"]["groups"]["CPC 3"]["n"] = 3
    d = ex.mask(d)  # the export rule: a part on fewer than 5 patients loses its numbers
    assert d["readout_by_group"]["CPC 3"]["q50"] is None
    assert d["excess_curve_by_group"]["groups"]["CPC 3"]["mean"] is None
    del d["roc"], d["calibration"]
    f = tmp_path / "plot_data.json"
    f.write_text(json.dumps(d))
    res = ps.draw_all(f, tmp_path / "out")
    assert set(res["skipped"]) == {"roc_calibration"}
    assert {p.stem for p in res["written"]} == {
        "readout_by_group",
        "excess_curve_by_group",
        "forest",
        "signal_quality",
    }


# ---- export masking used by the plots ----------------------------------------------------------
def test_export_masks_curves_on_small_n_but_not_design_constants():
    m = ex.mask({"curve": {"n": 2, "mean": [0.1, 0.2], "ci": [0.0, 1.0], "label": "x"},
                 "ring_size": 4, "rules_version": 1, "n_small": 3})  # fmt: skip
    assert m["curve"] == {"n": "<5", "mean": None, "ci": None, "label": "x"}
    assert m["ring_size"] == 4 and m["rules_version"] == 1 and m["n_small"] == "<5"


# ---- CLI ---------------------------------------------------------------------------------------
def test_cli_writes_next_to_the_export(tmp_path, capsys):
    d = _write(tmp_path / "results", *_pilot())
    assert plots_main(["pilot", str(d), "--rules", str(tmp_path / "none.yaml")]) == 0
    out = tmp_path / "results" / "plots" / "pilot"
    assert (out / "candidate_map.png").exists()
    f = tmp_path / "plot_data.json"
    f.write_text(json.dumps(synthetic_plot_data()))
    assert plots_main(["stats", str(f)]) == 0
    assert (tmp_path / "plots" / "forest.pdf").exists()
    assert "wrote" in capsys.readouterr().out
