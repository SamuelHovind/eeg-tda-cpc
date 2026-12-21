"""Stage 8 v2: the pilot's Stage 8 inputs, the export's group counts, the cohort specification, the
simulator (group sizes, marginal, correlations), the experiments and rules end to end on a small
synthetic export, and the chain check on a synthetic development cohort."""

import dataclasses
import json

import numpy as np
import pytest
import yaml

from eegtda.pilot.common import PatientInputs
from eegtda.pilot.export import cohort_groups, mask
from eegtda.pilot.stage8_inputs import QUANTILE_LEVELS, stage8_inputs
from eegtda.validation.__main__ import main as validation_main
from eegtda.validation.chain import chain_check, clique_edges, config_for_key, parse_key
from eegtda.validation.simulate import readout_parts, simulate
from eegtda.validation.spec import SpecError, load_spec, spearman_brown

from .stats_cohort import write_cohort

KEY = "cand_residperm_own_static_bars"


def _inputs(rng, n=30):
    out = []
    for i in range(n):
        topo = {f"cand_{t}_{nl}_{a}_{r}": np.array(float(rng.poisson(1.0)))
                for t in ("raw", "noderes", "noderes_dist", "residperm", "residperm_dist")
                for nl in ("own", "surr") for a in ("win", "static") for r in ("bars", "auc", "maxpers")}  # fmt: skip
        bm = {f"bm_{k}": float(rng.normal()) for k in ("amplitude", "clustering", "mean_dwpli")}
        bm["bm_suppression"] = 0.8 if i == 0 else 0.0
        nu = {"nu_recorded_min": float(rng.uniform(8, 30)), "nu_frac_unusable": 0.1,
              "nu_edge_noise_sd": 0.02, "nu_day": 1.0}  # fmt: skip
        out.append(PatientInputs(z=rng.normal(0, 0.05, (4, 171)), halves=None, surrogates=None,
                                 topology=topo, noise=nu, benchmarks=bm))  # fmt: skip
    return out


def test_stage8_inputs_are_aggregates_with_what_the_simulator_needs(cfg_pilot):
    rng = np.random.default_rng(0)
    s8 = stage8_inputs(cfg_pilot, _inputs(rng))
    assert s8["available"] and s8["n_pilot"] == 30
    assert s8["share_non_suppressed"] == pytest.approx(29 / 30)
    c = s8["candidates"][KEY]
    assert len(c["quantiles"]) == len(QUANTILE_LEVELS) and 0.025 <= QUANTILE_LEVELS.min()
    blk = s8["blocks"][c["block"]]
    k = len(blk["columns"])
    assert np.array(blk["correlation"]).shape == (k, k) and len(c["corr_with_block"]) == k
    assert blk["columns"][:3] == ["cq_triangles", "cq_4cliques", "cq_beta0_area"]
    rel = blk["reliability"]
    assert len(rel) == k and all(r is not None for r in rel[:3])  # clique counts split by window
    assert rel[blk["columns"].index("bm_clustering")] is not None
    assert rel[blk["columns"].index("bm_amplitude")] is None  # spectral: cannot be split here
    assert stage8_inputs(cfg_pilot, _inputs(rng, 3))["available"] is False
    # the Stage 9 spline adjusters: bm_amplitude is a comparator already, nu_edge_reliability is
    # added to the block only when every patient has it
    assert s8["adjusters"] == ["bm_amplitude"] and s8["adjuster_only"] == []
    inp = _inputs(rng)
    for p in inp:
        p.noise["nu_edge_reliability"] = float(rng.uniform(0.5, 1.0))
    s8 = stage8_inputs(cfg_pilot, inp)
    assert s8["adjuster_only"] == ["nu_edge_reliability"]
    assert s8["blocks"][c["block"]]["columns"][-1] == "nu_edge_reliability"


def test_cohort_groups_from_stage0_and_masked(tmp_path):
    class P:
        results = tmp_path

    (tmp_path / "cohort_cpc_distribution.csv").write_text(
        "cpc,confirmation,discovery,ineligible,total\n1,30,31,1,62\n2,7,8,1,16\n3,3,10,3,16\n"
        "4,5,5,0,10\n5,40,41,4,85\nmissing,0,0,1,1\n")  # fmt: skip
    g = cohort_groups(P)  # type: ignore[arg-type]
    assert g["subsets"]["confirmation"] == {"CPC 1-2": 37, "CPC 3": 3, "CPC 4-5": 45, "missing": 0}
    assert mask(g)["subsets"]["confirmation"]["CPC 3"] == "<5"


def _export(tmp_path, rng, groups=(100, 28, 122)):
    k = 16
    a = rng.normal(size=(k, k))
    corr = np.corrcoef(
        rng.normal(size=(300, k)) @ a * 0.3 + rng.normal(size=(300, k)), rowvar=False
    )
    cols = ["cq_triangles", "cq_4cliques", "cq_beta0_area"] + [f"bm_{i}" for i in range(9)] + \
        ["nu_recorded_min", "nu_frac_unusable", "nu_edge_noise_sd", "nu_day"]  # fmt: skip
    cr = np.zeros(k)
    cr[0], cr[3] = 0.3, -0.2
    q = np.quantile(rng.poisson(1.0, 5000), QUANTILE_LEVELS)
    rep = {"stage8_inputs": {"available": True, "n_pilot": 150, "covariates": cols[-4:],
                             "quantile_levels": QUANTILE_LEVELS.tolist(), "share_non_suppressed": 0.96,
                             "share_min_8": 0.95, "share_min_16": 0.4,
                             "blocks": {"residperm_static": {"n": 150, "columns": cols, "correlation": corr.tolist()}},
                             "candidates": {KEY: {"n": 150, "mean": 1.0, "sd": 1.0, "share_zero": 0.37,
                                                  "quantiles": q.tolist(), "corr_with_block": cr.tolist(),
                                                  "block": "residperm_static"}}},
           "reliability": {"candidates": {KEY: {"reliability": 0.5}}}}  # fmt: skip
    d = tmp_path / "export"
    d.mkdir()
    (d / "pilot_report.json").write_text(json.dumps(rep))
    (d / "decide_trace.json").write_text(json.dumps({"verdict": "GREEN", "chosen": KEY}))
    sub = dict(zip(("CPC 1-2", "CPC 3", "CPC 4-5"), groups))
    (d / "cohort_groups.json").write_text(
        json.dumps({"subsets": {"confirmation": {**sub, "missing": 0}}})
    )
    return d


def test_spec_reads_the_export_and_refuses_what_is_missing(tmp_path):
    rng = np.random.default_rng(1)
    d = _export(tmp_path, rng)
    spec = load_spec(d)
    assert spec.key == KEY and spec.groups == {"CPC 1-2": 96, "CPC 3": 27, "CPC 4-5": 117}
    assert spec.is_count and spec.reliability == 0.5
    assert spearman_brown(0.5, 2) == pytest.approx(2 / 3)
    rep = json.loads((d / "pilot_report.json").read_text())
    rep["reliability"]["candidates"][KEY]["reliability"] = None  # masked
    (d / "pilot_report.json").write_text(json.dumps(rep))
    with pytest.raises(SpecError, match="reliability"):
        load_spec(d)
    (d / "pilot_report.json").write_text(json.dumps({}))
    with pytest.raises(SpecError, match="rerun Stage 7"):
        load_spec(d)


def test_simulator_matches_sizes_marginal_and_correlations(tmp_path):
    rng = np.random.default_rng(2)
    spec = load_spec(_export(tmp_path, rng))
    d = simulate(spec, "null", 0.0, rng)
    assert np.bincount(d.group).tolist() == [96, 27, 117]
    assert set(np.unique(d.readout)) <= set(np.round(spec.quantiles))
    big = spec.scaled(20)
    dd = simulate(big, "unique", 0.0, rng)
    r = np.corrcoef(dd.readout, dd.comparators["cq_triangles"])[0, 1]
    assert 0.15 < r < 0.35  # pilot 0.30, attenuated by the count marginal
    _, _, v_u, v_e = readout_parts(spec)
    assert v_e == pytest.approx(0.5) and v_u > 0
    # spline adjusters as in Stage 9: no linear term for a comparator, all terms for the rest
    spec2 = dataclasses.replace(spec, adjusters=["bm_2", "bm_8"], adjuster_only=["bm_8"])
    d2 = simulate(spec2, "null", 0.0, rng)
    assert list(d2.adjusters.columns) == ["bm_2_rcs1", "bm_2_rcs2", "bm_8_rcs0", "bm_8_rcs1",
                                          "bm_8_rcs2"]  # fmt: skip
    assert "bm_8" not in d2.comparators.columns and "bm_8" not in spec2.comparator_columns()
    assert "bm_2" in d2.comparators.columns


def test_validation_end_to_end_on_a_small_export(tmp_path, cfg_pilot):
    rng = np.random.default_rng(3)
    d = _export(tmp_path, rng)
    rules = yaml.safe_load(open(cfg_pilot.root / "configs" / "validation_rules.yaml"))
    rules["simulations"].update(n_sims=60, n_permutations=99)
    rules["rules"]["lr_method"].update(n_sims_permutation=20, n_permutations_lr=19)
    rules["rules"]["comparator_reduction"]["n_sims"] = 20
    rules["effects"]["sizes"] = [0.0, 1.0]
    rf = tmp_path / "rules.yaml"
    rf.write_text(yaml.safe_dump(rules))
    out = tmp_path / "val"
    assert validation_main(["run", str(d), "--config", str(cfg_pilot.root / "configs" / "default.yaml"),
                            "--rules", str(rf), "--out", str(out)]) == 0  # fmt: skip
    rep = json.loads((out / "report.json").read_text())
    assert rep["key"] == KEY and rep["n"] == 240
    assert rep["calibration"]["null"]["trend"]["rate"] <= 0.15
    assert (
        rep["calibration"]["classical"]["trend"]["rate"]
        > rep["calibration"]["classical"]["incremental"]["rate"]
    )
    assert rep["power"]["trend"][1] > 0.5
    rec = yaml.safe_load((out / "recommendations.yaml").read_text())
    assert set(rec) >= {
        "stats.lr_method",
        "comparator_reduction",
        "analysis_minutes",
        "stats.n_permutations",
    }
    assert rec["stats.n_permutations"] >= 6000
    assert rep["contrasts"]["CPC 1-2 vs 3"] is False  # 27 CPC 3 patients < 30
    rc = rep["residual_confounding"]
    assert rc["reliability_source"] == "rules default" and rc["comparator"] == "cq_triangles"
    assert rec["incremental_interpretation"] in ("beyond_classical", "adds_to_measured_comparators")
    assert (out / "stage8_error_rates.png").exists() and (out / "stage8_power.pdf").exists()


def test_chain_check_rings_and_cliques(cfg_pilot):
    rng = np.random.default_rng(4)
    e = clique_edges(rng)
    assert e.size == 6 and len(set(e.tolist())) == 6
    c = write_cohort(cfg_pilot, n=160, effect="none", seed=5)
    topo = dataclasses.replace(c.topology, perm_null_orders=30, rank_null_orders=100)
    c = dataclasses.replace(c, topology=topo)
    rings = chain_check(c, "rings", shares=(0.0, 0.5, 1.0), strength_sd=8.0)
    assert rings["planted_by_group"]["CPC 1-2"] == 0 and rings["planted_by_group"]["CPC 4-5"] > 0
    assert rings["primary"]["p"] < 0.05 and rings["primary"]["estimate"] > 0
    with pytest.raises(ValueError):
        chain_check(c, "spirals")


def test_chain_key_parsing_and_override(cfg_pilot):
    assert parse_key("cand_noderes_dist_surr_win_auc") == ("noderes_dist", "surr", "win", "auc")
    with pytest.raises(ValueError):
        parse_key("cand_spiral_surr_win_auc")
    from eegtda.stats.data import decision_values
    from eegtda.topology.candidates import primary_key

    for key in ("cand_residperm_dist_own_static_bars", "cand_raw_surr_win_maxpers"):
        assert primary_key(decision_values(config_for_key(cfg_pilot, key))) == key


def test_chain_scores_a_surrogate_candidate_against_surrogates_and_flags_blind_candidates(cfg_pilot):
    from eegtda.paths import Paths

    c = write_cohort(cfg_pilot, n=60, effect="none", seed=6, surrogates=True)
    c = dataclasses.replace(c, topology=dataclasses.replace(c.topology, rank_null_orders=60))
    key = "cand_residperm_surr_win_bars"
    pdir = Paths.from_config(c).pilot_dir
    pdir.mkdir(parents=True, exist_ok=True)
    blind = {"candidates": {"residperm_surr_win": {"strengths_sd": {
        "4": {"detection": {"rate": 0.1}, "unplanted": {"rate": 0.05}}}}}}  # fmt: skip
    (pdir / "planted_loops.json").write_text(json.dumps(blind))
    res = chain_check(c, "rings", shares=(0.0, 0.0, 0.0), strength_sd=4.0, key=key)
    assert res["key"] == key and res["n"] >= 25  # the discovery half
    assert res["stage7_planted"]["sees_rings"] is False
    assert res["as_expected"] is None and "inconclusive" in res["expected"]
    blind["candidates"]["residperm_surr_win"]["strengths_sd"]["4"]["detection"]["rate"] = 0.9
    (pdir / "planted_loops.json").write_text(json.dumps(blind))
    res = chain_check(c, "rings", shares=(0.0, 0.0, 0.0), strength_sd=4.0, key=key)
    assert res["as_expected"] is False  # sees rings, none planted: a real miss
    none = chain_check(c, "none", key=key)
    assert none["stage7_planted"] is None and none["as_expected"] in (True, False)


def test_stage8_reruns_the_incremental_checks_with_the_permutation_lr(tmp_path, cfg_pilot, monkeypatch):
    from eegtda.validation import experiments

    def fake_run_many(c, spec, scenario, size, n_sims, seed, jobs=1, pca=False, rho=0.8):
        perm = c.stats.lr_method == "permutation"
        rate_inc = 0.05 if perm else 0.12  # the asymptotic LR is too liberal, the permutation LR not
        hits = int(round(rate_inc * n_sims))
        return [{"p_trend": 0.5, "p_inc": 0.01 if i < hits else 0.5, "effect": 0.0}
                for i in range(n_sims)]

    monkeypatch.setattr(experiments, "run_many", fake_run_many)
    spec = load_spec(_export(tmp_path, np.random.default_rng(7)))
    rules = yaml.safe_load(open(cfg_pilot.root / "configs" / "validation_rules.yaml"))
    rules["simulations"]["n_sims"] = 200
    rules["effects"]["sizes"] = [0.0]
    rep = experiments.validate(cfg_pilot, spec, rules, log=lambda *_: None)
    assert rep["recommendations"]["stats.lr_method"]["value"] == "permutation"
    assert rep["checks_asymptotic_lr"]["classical: incremental at level"] is False
    assert rep["checks"]["classical: incremental at level"] is True
    assert rep["checks"]["null: incremental at level"] is True
    assert rep["calibration"]["nuisance"]["incremental_permutation_lr"]["rate"] == pytest.approx(0.05)
    from eegtda.validation.plots import error_rates

    assert all(p.exists() for p in error_rates(rep, rules["calibration"]["band"], tmp_path))
