"""The two study commands: decision rule, CPC test, one-time guard, resume, masked export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from eegtda import cpc_test, study
from eegtda.config import Config
from eegtda.paths import Paths

RULES = yaml.safe_load((Path(__file__).parents[1] / "configs" / "m1_rules.yaml").read_text(encoding="utf-8"))


def _report(unique=True, reliable=True, measurable=True, signal=True):
    v = {"gates": {"reliable": reliable, "unique": unique if reliable else "not assessed"}}
    return {"measurable": {"pass": measurable}, "calibrated": {"pass": True},
            "readouts": {"longest_avg": v, "count_avg": {"gates": {"reliable": False, "unique": "not assessed"}}},
            "signal": {"gates": {"reliable": True, "unique": signal}}}  # fmt: skip


def test_decision_rule():
    few = "too few patients"
    d = study.decide(_report(unique=few, signal=few), _report(), "x")  # the pilot cannot judge unique
    assert d["measures"] == ["longest_avg", "loops"] and d["exploratory"] == []
    d = study.decide(_report(), _report(unique=False, signal=few), "x")
    assert d["measures"] == [] and d["exploratory"] == ["longest_avg", "loops"]
    assert "too few" in d["reasons"]["loops"]
    d = study.decide(_report(measurable=False), _report(), "x")  # coupling fails in the pilot
    assert d["measures"] == ["loops"] and d["exploratory"] == []
    d = study.decide(_report(), _report(reliable=False, signal=False), "x")
    assert d["measures"] == [] and d["exploratory"] == ["loops"]


def test_a_coupling_measure_left_out_of_the_rules_is_reported_only():
    d = study.decide(_report(), _report(), "x", judged=("count_avg",))
    assert d["measures"] == ["loops"] and d["exploratory"] == ["longest_avg"]
    assert not d["gives_reliable_information_ordinary_measures_do_not"]["coupling"]
    assert "reported only" in d["reasons"]["longest_avg"]
    assert study.milestone1.judged_coupling({"judged_coupling": ["longest_avg"]}) == ("longest_avg",)
    with pytest.raises(ValueError, match="options"):
        study.milestone1.judged_coupling({"judged_coupling": ["typo"]})


@pytest.fixture
def vcfg(tmp_configs: Path) -> Config:
    return study._load(tmp_configs / "viking.yaml")


def _cohort(monkeypatch, cfg: Config, effect: float, n: int = 150):
    """n patients in memory: `loops` moves with the outcome group by `effect` SD per step."""
    rng = np.random.default_rng(3)
    cpc = np.array([1, 1, 3, 5, 5])[np.arange(n) % 5]
    grp = np.array([0, 0, 1, 2, 2])[np.arange(n) % 5]
    other = rng.normal(size=(n, 5)) @ rng.normal(size=(5, 33)) + rng.normal(size=(n, 33))
    ids = [f"PAT{i:04d}" for i in range(n)]
    ps = [{"id": i, "pn_suppression": 0.1, "pn_n_recordings": 1.0, "dl_spatial": rng.normal(size=28), "k": k,
           "dl_loops": effect * grp[k] + rng.normal(), "m1_ta_longest_avg": rng.normal(),
           "m1_ta_count_avg": rng.normal(), "m1_ta_total": 1.0, "m1_ta_maxlog": rng.normal(),
           "m1_ta_loop_nodes": float(rng.integers(4, 8))}
          for k, i in enumerate(ids)]  # fmt: skip
    ps[0]["pn_suppression"] = 0.9
    ps[1]["dl_loops"] = np.nan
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
    rep = cpc_test.run(vcfg, _fast(RULES), ["loops", "longest_avg"], [])
    a, b = rep["results"]["loops"], rep["results"]["longest_avg"]
    assert a["n"] == 148 and b["n"] == 149  # one suppressed, one without the signal measure
    assert a["trend"]["significant"] and a["trend"]["sd_per_group_step"] > 0.3 and a["added"]["significant"]
    assert a["added"]["ordinary_measures"] == 61 and b["added"]["ordinary_measures"] == 33
    assert a["added"]["auroc_gain"]["estimate"] > 0.05
    assert not b["trend"]["significant"] and not b["added"]["significant"]
    assert rep["n_tests"] == 4 and rep["losses"]["not suppressed (analysed)"]["1-2"] == "59"
    assert "adds to ordinary measures" in "\n".join(cpc_test.table(rep))


def test_every_measure_is_reported_but_only_passed_ones_are_tested(monkeypatch, vcfg):
    _cohort(monkeypatch, vcfg, effect=0.7)
    rep = cpc_test.run(vcfg, _fast(RULES), ["longest_avg"], ["loops"])
    assert set(rep["results"]) == set(cpc_test.ALL) and rep["n_tests"] == 2
    for name, v in rep["results"].items():
        assert ("p" in v.get("trend", {})) == ("added" in v) == (name == "longest_avg")
    assert rep["results"]["loops"]["trend"]["sd_per_group_step"] > 0.3
    assert rep["results"]["total"]["not_tested"] == "the same value in every patient"
    none = cpc_test.run(vcfg, _fast(RULES), [], [])
    assert none["n_tests"] == 0 and "nothing was tested" in none["note"]
    assert set(none["results"]) == set(cpc_test.ALL) and "added" not in none["results"]["loops"]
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
