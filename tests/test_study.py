"""The two study commands: decision rule, CPC test, one-time guard, resume, masked export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from eegtda import cpc_test, study
from eegtda.classify import compare
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.topology.one_electrode import GRID, MEASURES, N_VECTOR, key

RULES = yaml.safe_load((Path(__file__).parents[1] / "configs" / "m1_rules.yaml").read_text(encoding="utf-8"))


def _report(unique=True, reliable=True, measurable=True, signal=True):
    v = {"gates": {"reliable": reliable, "unique": unique if reliable else "not assessed"}}
    return {"measurable": {"pass": measurable}, "calibrated": {"pass": True},
            "readouts": {"longest_avg": v, **{k: {"gates": {"reliable": False, "unique": "not assessed"}} for k in ("total_avg", "entropy_avg")}},
            "signal": {"measures": {c: {"gates": {"reliable": c == "entropy", "unique": signal if c == "entropy" else "not assessed"}}
                                    for c in ("total", "number", "entropy")}}}  # fmt: skip


def test_decision_rule():
    few = "too few patients"
    d = study.decide(_report(unique=few, signal=few), _report(), "x")  # the pilot cannot judge unique
    assert d["measures"] == ["longest_avg", "signal_entropy"] and d["exploratory"] == []
    d = study.decide(_report(), _report(unique=False, signal=few), "x")
    assert d["measures"] == [] and d["exploratory"] == ["longest_avg", "signal_entropy"]
    assert "too few" in d["reasons"]["signal_entropy"]
    d = study.decide(_report(measurable=False), _report(), "x")  # coupling fails in the pilot
    assert d["measures"] == ["signal_entropy"] and d["exploratory"] == []
    d = study.decide(_report(), _report(reliable=False, signal=False), "x")
    assert d["measures"] == [] and d["exploratory"] == ["signal_entropy"]


def test_a_coupling_measure_left_out_of_the_rules_is_reported_only():
    d = study.decide(_report(), _report(), "x", judged=("total_avg",))
    assert d["measures"] == ["signal_entropy"] and d["exploratory"] == ["longest_avg"]
    assert not d["gives_reliable_information_ordinary_measures_do_not"]["coupling"]
    assert "reported only" in d["reasons"]["longest_avg"]
    assert study.milestone1.judged_coupling({"judged_coupling": ["longest_avg"]}) == ("longest_avg",)
    with pytest.raises(ValueError, match="options"):
        study.milestone1.judged_coupling({"judged_coupling": ["typo"]})
    with pytest.raises(ValueError, match="options"):
        study.milestone1.judged_signal({"judged_signal": ["typo"]})
    assert "signal_longest" not in study.decide(_report(), _report(), "x")["reasons"]
    assert "signal_longest" in study.decide(_report(), _report(), "x", judged_signal=("longest",))["reasons"]


@pytest.fixture
def vcfg(tmp_configs: Path) -> Config:
    return study._load(tmp_configs / "viking.yaml")


def _cohort(monkeypatch, cfg: Config, effect: float, n: int = 150):
    """n patients in memory: `signal_entropy` moves with the outcome group by `effect` SD per step."""
    rng = np.random.default_rng(3)
    cpc = np.array([1, 1, 3, 5, 5])[np.arange(n) % 5]
    grp = np.array([0, 0, 1, 2, 2])[np.arange(n) % 5]
    other = rng.normal(size=(n, 5)) @ rng.normal(size=(5, 33)) + rng.normal(size=(n, 33))
    ids = [f"PAT{i:04d}" for i in range(n)]
    ps = [{"id": i, "pn_suppression": 0.1, "pn_n_recordings": 1.0, "dl_spatial": rng.normal(size=28), "k": k,
           **{key(c): rng.normal() for c in MEASURES}, "e1_entropy": effect * grp[k] + rng.normal(),
           "e1_vec": rng.normal(size=N_VECTOR), "e1_vec_surr": rng.normal(size=N_VECTOR), "m1_ta_vec": rng.normal(size=5),
           "m1_ta_longest_avg": rng.normal(),
           "m1_ta_count_avg": rng.normal(), "m1_ta_total_avg": 1.0, "m1_ta_entropy_avg": rng.normal(), "m1_ta_landscape_avg": 0.1 * k,
           "m1_ta_curve": rng.normal(size=171), "dl_betti0": rng.normal(), "m1_ta_maxlog": rng.normal(),
           "m1_ta_loop_nodes": float(rng.integers(4, 8))}
          for k, i in enumerate(ids)]  # fmt: skip
    ps[0]["pn_suppression"] = 0.9
    ps[1]["e1_entropy"] = np.nan
    p = Paths.from_config(cfg)
    p.cohort_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"patient_id": ids, "cpc": cpc.astype(float)}).to_parquet(p.outcomes_table)
    pd.DataFrame({"patient_id": ids, "sex": ["M", "F", None] * (n // 3), "eligible": True}).to_parquet(p.patients_table)
    pd.DataFrame({"patient_id": ids, "recording_id": ids, "layout_id": "L", "file_order": 0,
                  "analysed": True}).to_parquet(p.recordings_table)  # fmt: skip
    monkeypatch.setattr(cpc_test, "load", lambda *_: ps)
    monkeypatch.setattr(cpc_test, "comparator_matrices", lambda pop: (other[[q["k"] for q in pop]], None))


def _fast(rules: dict) -> dict:
    return {**rules, "cpc_test": {**rules["cpc_test"], "n_permutations": 400, "n_permutations_added": 100}}


def test_cpc_test_finds_a_planted_relation_and_not_noise(monkeypatch, vcfg):
    _cohort(monkeypatch, vcfg, effect=0.7)
    rep = cpc_test.run(vcfg, _fast(RULES), ["signal_entropy", "longest_avg"], [])
    a, b = rep["results"]["signal_entropy"], rep["results"]["longest_avg"]
    assert a["n"] == 148 and b["n"] == 149  # one suppressed, one without the signal measure
    assert a["trend"]["significant"] and a["trend"]["sd_per_group_step"] > 0.3 and a["added"]["significant"]
    assert a["added"]["ordinary_measures"] == 61 and b["added"]["ordinary_measures"] == 31
    assert a["added"]["auroc_gain"]["estimate"] > 0.05
    assert not b["trend"]["significant"] and not b["added"]["significant"]
    assert rep["n_tests"] == 4 and rep["losses"]["not suppressed (analysed)"]["1-2"] == "59"
    assert [len(c["CPC 4-5"]["mean"]) for c in rep["betti1_curves"].values()] == [171, GRID.size, GRID.size]
    assert a["auroc_alone"]["ci"][0] > 0.6 and b["auroc_alone"]["ci"][0] < 0.5 < b["auroc_alone"]["ci"][1]
    assert len(a["groups"]["CPC 3"]["q25_q50_q75"]) == 3 and rep["ordinary_measures_together"]["measures"] == 61
    assert "adds to ordinary measures" in "\n".join(cpc_test.table(rep))


def test_every_measure_is_reported_but_only_passed_ones_are_tested(monkeypatch, vcfg):
    _cohort(monkeypatch, vcfg, effect=0.7)
    rep = cpc_test.run(vcfg, _fast(RULES), ["longest_avg"], ["signal_entropy"])
    assert set(rep["results"]) == set(cpc_test.ALL) and rep["n_tests"] == 2
    for name, v in rep["results"].items():
        assert ("p" in v.get("trend", {})) == ("added" in v) == (name == "longest_avg")
    assert rep["results"]["signal_entropy"]["trend"]["sd_per_group_step"] > 0.3
    assert rep["results"]["total_avg"]["not_tested"] == "the same value in every patient"
    none = cpc_test.run(vcfg, _fast(RULES), [], [])
    assert none["n_tests"] == 0 and "nothing was tested" in none["note"]
    assert set(none["results"]) == set(cpc_test.ALL) and "added" not in none["results"]["signal_entropy"]
    lines = "\n".join(cpc_test.table(none))
    assert all(n in lines for n in cpc_test.ALL) and "p =" not in lines


def test_cpc_part_runs_once_and_export_is_masked(monkeypatch, vcfg, tmp_configs, capsys):
    cfg_file, d = str(tmp_configs / "viking.yaml"), Paths.from_config(vcfg).results / "study"
    assert study.main(["--config", cfg_file, "--cpc"]) == 1  # blind part missing
    _cohort(monkeypatch, vcfg, effect=0.0)
    monkeypatch.setattr(study, "_rules", lambda _: _fast(RULES))
    study._json(d / "decision.json", study.decide(_report(), _report(), "all patients"))
    study._json(d / "code.json", {"started_with": "older"})
    assert study.main(["--config", cfg_file, "--cpc"]) == 1  # other code than the blind part
    study._json(d / "code.json", {"started_with": study.fingerprint(vcfg)["code_and_settings"]})
    assert study.main(["--config", cfg_file, "--cpc"]) == 0
    out = Paths.from_config(vcfg).results / "export" / "study"
    assert {f.name for f in out.iterdir()} == {"MANIFEST.txt", "decision.json", "cpc_test.json", "summary.txt",
                                               "settings.json"}  # fmt: skip
    assert not any("PAT0" in f.read_text(encoding="utf-8") for f in out.iterdir())
    capsys.readouterr()
    assert study.main(["--config", cfg_file, "--cpc"]) == 1
    assert "run once" in capsys.readouterr().out


def test_recording_length_is_locked_outside_configs(monkeypatch, vcfg, tmp_configs):
    tab = {f"{m}_min": {"n": n} for m, n in ((6, 100), (8, 100), (10, 97), (12, 80), (14, 80), (16, 60), (20, 20))}
    monkeypatch.setattr(study.milestone1, "minutes_table", lambda *_: tab)
    monkeypatch.setattr(study, "load_patient_ids", lambda *_: [])
    assert study.lock_minutes(vcfg, RULES) == 10 == study._load(tmp_configs / "viking.yaml").decisions.get("analysis_minutes")
    assert "analysis_minutes" not in (tmp_configs / "decisions.locked.yaml").read_text(encoding="utf-8")


def test_real_run_config_and_old_stages(vcfg):
    from eegtda.pipeline import run_stage

    assert not vcfg.topology.legacy_candidates and vcfg.connectivity.n_surrogates == 0
    with pytest.raises(RuntimeError, match="eegtda.study"):
        run_stage(9, vcfg)


def test_resume_skips_finished_and_retries_failed(monkeypatch, vcfg, capsys):
    from eegtda import pipeline
    from eegtda.cohort import split

    seen, bad = [], {"B"}

    def fake(stage, cfg, pid):
        seen.append(pid)
        if pid in bad:
            raise ValueError("x")

    monkeypatch.setattr(pipeline, "_run_one", fake)
    monkeypatch.setattr(split, "load_patient_ids", lambda *a: ["A", "B", "C"])
    pipeline.run_stage(1, vcfg, resume=True)
    assert pipeline.count_done(vcfg, 1) == 2 and pipeline.count_done(vcfg, 1, failed=True) == 1
    assert "3/3 100%" in capsys.readouterr().out  # the bar counts failed patients too
    pipeline.run_stage(1, vcfg, resume=True)  # only the failed one again; not "every patient failed"
    assert seen == ["A", "B", "C", "B"]
    bad.clear()
    pipeline.run_stage(1, vcfg, resume=True)
    pipeline.run_stage(1, vcfg, resume=True)
    assert seen[4:] == ["B"] and pipeline.count_done(vcfg, 1) == 3
    assert json.loads((Paths.from_config(vcfg).results / "failures" / "stage1.json").read_text()) == []


def test_progress_line_and_terminal_width(monkeypatch):
    import io

    from eegtda.utils import progress

    s = progress.line("Stage 4", 79, 190, 79, 45 * 60)
    assert "79/190  42%" in s and "45 min used" in s and "about 1 h 03 min left" in s
    assert "estimating" in progress.line("x", 5, 10, 0, 1.0) and "left" not in progress.line("x", 10, 10, 5, 9.0)

    class Tty(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr(progress.shutil, "get_terminal_size", lambda: progress.shutil.os.terminal_size((70, 20)))
    out = Tty()
    with progress.Progress("Stage 4 loops", 190, lambda: 79, every=0.01, stream=out):
        pass
    lines = out.getvalue().rstrip("\n").split("\r")[1:]
    assert lines and max(map(len, lines)) <= 69 and out.getvalue().isascii()


def test_new_version_keeps_the_stages_moves_the_reports_and_stops_after_the_cpc_test(vcfg):
    p = Paths.from_config(vcfg)
    d = p.results / "study"
    for f in (d / "code.json", d / "decision.json", d / "minutes.json", p.results / "milestone1" / "r.json",
              p.results / "progress" / "stage3" / "a", p.results / "progress" / "stage4" / "a"):  # fmt: skip
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text('{"started_with": "old"}', encoding="utf-8")
    assert study._new_version(p, "new")
    code = study._read(d / "code.json")
    assert code["started_with"] == "new"
    assert code["earlier_versions"] == [{"code_and_settings": "old", "blind_part_had_finished": True}]
    assert (d / "minutes.json").exists() and not (d / "decision.json").exists()
    assert (p.results / "progress" / "stage3" / "a").exists() and not (p.results / "progress" / "stage4").exists()
    assert (p.results / "earlier_version_1" / "milestone1" / "r.json").exists()
    (d / "cpc_test.lock.json").write_text("{}", encoding="utf-8")
    assert not study._new_version(p, "newer") and study._read(d / "code.json")["started_with"] == "new"


def test_groups_smaller_than_the_limit_show_no_quartiles():
    g = cpc_test._quartiles(np.arange(30.0), np.repeat([0, 1, 2], [20, 7, 3]), 20)
    assert "q25_q50_q75" in g["CPC 1-2"] and g["CPC 3"] == {"n": 7} and g["CPC 4-5"] == {"n": 3}


def test_a_measure_that_only_repeats_cliques_is_called_network_structure():
    r = _report()
    r["readouts"]["longest_avg"]["beyond_cliques"] = False
    d = study.decide(r, r, "x")
    assert "longest_avg" in d["measures"] and "not loops specifically" in d["reasons"]["longest_avg"]
    for calm, said in ((0.2, True), (float("nan"), True), (0.8, False)):
        r["signal"]["measures"]["entropy"]["reliability_little_suppression"] = calm
        assert ("may only reflect bursts" in study.decide(r, r, "x")["reasons"]["signal_entropy"]) is said


def test_svm_gain_needs_information_of_its_own():
    rng = np.random.default_rng(1)
    f = rng.normal(size=(300, 4))
    own = rng.normal(size=300)
    x = f @ rng.normal(size=(4, 20)) + rng.normal(size=(300, 20))
    y = (f[:, 0] + own + 0.7 * rng.normal(size=300) > -0.3).astype(int)
    wave = np.sin(np.arange(40) / 6)
    kw = {"seed": 0, "n_repeats": 1, "n_boot": 200}
    new = compare(x, np.outer(own, wave) + 0.5 * rng.normal(size=(300, 40)), y, **kw)
    old = compare(x, f @ rng.normal(size=(4, 40)) + rng.normal(size=(300, 40)), y, **kw)
    assert new["gain"]["ci"][0] > 0.02 and old["topology"]["auroc"] > 0.6 and old["gain"]["ci"][0] < 0.005 > old["gain"]["estimate"] - 0.03
