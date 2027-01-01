"""The study command: order, restart, one start at a time, one CPC test, what is exported."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from eegtda import checks, cpc_test, milestone1, pipeline, study
from eegtda.cohort import data_use
from eegtda.config import Config, ConfigError
from eegtda.paths import Paths
from eegtda.utils.files import only_one, save_npz, whole

from .cohort import cohort, use


@pytest.fixture
def ready(monkeypatch, tmp_configs):
    """A study whose Stages 0-4 are done: made-up patients, saved as the stages would save them."""
    f = tmp_configs / "default.yaml"
    f.write_text(f.read_text().replace("n_bootstrap: 2000", "n_bootstrap: 30").replace("n_repeats: 3", "n_repeats: 1"))
    r = tmp_configs / "m1_rules.yaml"
    r.write_text(r.read_text().replace("n_permutations: 1000", "n_permutations: 19"))
    config = str(tmp_configs / "viking.yaml")
    ps, cpc = cohort(120, own=0.5)
    calls = []
    for limit in (None, 5):
        use(study._load(config, limit), ps, cpc)
    block = {"files": {"total": "120", "SELECTED": "120"}}
    monkeypatch.setattr(study.preflight, "main", lambda cfg: 0)
    monkeypatch.setattr(milestone1, "minutes_table", lambda cfg, ids: {f"{k}_min": {"n": 120 if k <= 10 else 60} for k in milestone1.MINUTES})
    monkeypatch.setattr(data_use, "selection", lambda cfg: block)
    monkeypatch.setattr(data_use, "processing", lambda cfg, s: block)
    for name in ("before_the_test", "minutes_and_days"):  # these need the files of the real stages; see test_whole_chain
        monkeypatch.setattr(checks, name, lambda cfg, s: {"a check": "120"})
    monkeypatch.setattr(study, "run_stage", lambda s, cfg, n_jobs=1, resume=False: calls.append((s, cfg.analysis_minutes)))
    return config, calls


def test_the_whole_order_and_only_once(ready, capsys):
    config, calls = ready
    assert study.main(["--config", config, "--cpc"]) == 1 and "part 1 first" in capsys.readouterr().out
    assert study.main(["--config", config]) == 0
    assert calls == [(0, None), (1, None), (2, None), (3, 10), (4, 10)]
    paths = Paths.from_config(Config.load(config))
    out = paths.results / "export" / "study"
    assert "not run yet" in (out / "summary.txt").read_text() and not (out / "cpc_test.json").exists()
    flow = (out / "cohort_flow.csv").read_text()
    assert "enough usable minutes" in flow and "analysed (not mostly suppressed)" in flow
    assert "minutes" not in json.loads((out / "milestone1.json").read_text())
    assert study.main(["--config", config]) == 0  # part 1 again is allowed before the CPC test
    assert study.main(["--config", config, "--cpc"]) == 0
    text = "".join(f.read_text() for f in out.iterdir())
    assert "CPC TEST" in text and "FEASIBILITY" in text and "patient-0" not in text and (out / "cpc_test.json").exists()
    assert (out / "cohort_flow.csv").read_text() == flow  # one table for both exports
    capsys.readouterr()
    assert study.main(["--config", config, "--cpc"]) == 1 and "run once" in capsys.readouterr().out
    assert study.main(["--config", config]) == 1 and "can no longer be run" in capsys.readouterr().out


def test_changed_settings_and_failed_patients_stop_it(ready, capsys, tmp_configs):
    config, _ = ready
    assert study.main(["--config", config]) == 0
    cfg = Config.load(config)
    pipeline._marker(cfg, 4, "patient-001").unlink()
    capsys.readouterr()
    assert study.main(["--config", config, "--cpc"]) == 1 and "not finished for every patient" in capsys.readouterr().out
    pipeline._mark(cfg, 4, "patient-001", failed=True)
    assert study.main(["--config", config, "--cpc"]) == 1 and "--accept-failed" in capsys.readouterr().out
    f = tmp_configs / "m1_rules.yaml"
    old = f.read_text()
    f.write_text(old.replace("base: 8", "base: 6"))
    assert study.main(["--config", config, "--cpc", "--accept-failed"]) == 1 and "changed" in capsys.readouterr().out
    f.write_text(old)
    assert study.main(["--config", config, "--cpc", "--accept-failed"]) == 0


def test_an_unfinished_part_1_leaves_nothing_for_the_cpc_test(ready, capsys, monkeypatch):
    config, _ = ready
    assert study.main(["--config", config]) == 0
    monkeypatch.setattr(study, "run_stage", lambda s, cfg, n_jobs=1, resume=False: 1 / 0 if s == 4 else None)
    with pytest.raises(ZeroDivisionError):
        study.main(["--config", config])
    assert study.main(["--config", config, "--cpc"]) == 1 and "part 1 first" in capsys.readouterr().out


def test_another_set_of_patients_is_noticed(ready, capsys):
    config, _ = ready
    assert study.main(["--config", config]) == 0
    t = Paths.from_config(Config.load(config)).patients_table
    p = pd.read_parquet(t)
    p.loc[p["patient_id"] == "patient-007", "eligible"] = False
    p.to_parquet(t)
    capsys.readouterr()
    assert study.main(["--config", config]) == 1 and "another set of patients" in capsys.readouterr().out
    assert study.main(["--config", config, "--cpc"]) == 1


def test_the_recording_length_waits_for_failed_patients(ready, capsys):
    config, _ = ready
    cfg = Config.load(config)
    for i in (1, 2):
        pipeline._mark(cfg, 1, f"patient-00{i}", failed=True)
        pipeline._mark(cfg, 2, f"patient-00{i}", failed=True)  # the same patient is counted once
    assert len(pipeline.failed_ids(cfg)) == 2
    assert study.main(["--config", config]) == 1 and "recording length" in capsys.readouterr().out
    assert study.main(["--config", config, "--accept-failed"]) == 0


def test_a_crashed_cpc_test_may_be_repeated_and_is_counted(ready, monkeypatch):
    config, _ = ready
    study.main(["--config", config])
    real = cpc_test.run
    monkeypatch.setattr(cpc_test, "run", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        study.main(["--config", config, "--cpc"])
    monkeypatch.setattr(cpc_test, "run", real)
    assert study.main(["--config", config, "--cpc"]) == 0
    d = Paths.from_config(Config.load(config)).results / "study"
    assert json.loads((d / "cpc_test.lock.json").read_text())["attempts"] == 2


def test_two_starts_at_once_are_refused(ready, capsys):
    config, calls = ready
    held = only_one(Paths.from_config(Config.load(config)).results / "study" / "running.lock")
    assert study.main(["--config", config]) == 1 and "already running" in capsys.readouterr().out and not calls
    held.close()
    assert study.main(["--config", config, "--status"]) == 0


def test_a_test_run_has_folders_of_its_own_and_no_cpc_test(ready):
    config, calls = ready
    cfg = Config.load(config)
    assert study.main(["--config", config, "--limit", "5"]) == 0 and len(calls) == 5
    assert (cfg.root / f"{cfg.paths.results_dir}_test" / "export" / "study" / "summary.txt").exists()
    assert not (Paths.from_config(cfg).results / "study" / "milestone1.json").exists()
    with pytest.raises(SystemExit):
        study.main(["--config", config, "--limit", "5", "--cpc"])


def test_a_crash_leaves_no_half_file(tmp_path):
    save_npz(tmp_path / "a.npz", {"x": np.arange(3)})
    with pytest.raises(RuntimeError), whole(tmp_path / "a.npz") as f:
        f.write(b"half")
        raise RuntimeError
    assert np.load(tmp_path / "a.npz")["x"].tolist() == [0, 1, 2]


def test_restart_skips_the_finished_and_tries_the_failed_again(monkeypatch, cfg, tmp_path):
    from eegtda.cohort import metadata
    from eegtda.windows import stage

    cfg, seen, broken = dataclasses.replace(cfg, root=tmp_path), [], {"b"}
    monkeypatch.setattr(metadata, "eligible_ids", lambda c: ["a", "b", "c"])

    def one(c, patient_id):
        seen.append(patient_id)
        if patient_id in broken:
            raise OSError("drive gone")

    monkeypatch.setattr(stage, "run", one)
    pipeline.run_stage(2, cfg, resume=True)
    assert pipeline.count_done(cfg, 2) == 2 and pipeline.count_done(cfg, 2, failed=True) == 1
    broken.clear()
    pipeline.run_stage(2, cfg, resume=True)
    assert seen == ["a", "b", "c", "b"] and pipeline.count_done(cfg, 2, failed=True) == 0


def test_a_stage_cannot_read_cpc(monkeypatch, cfg, tmp_path):
    from eegtda.cohort import metadata
    from eegtda.topology import stage

    cfg = dataclasses.replace(cfg, root=tmp_path)
    use(cfg, *cohort(3))
    pipeline._marker(cfg, 4, "patient-000").unlink()
    monkeypatch.setattr(stage, "run", lambda c, patient_id: metadata.load_outcomes(c))
    with pytest.raises(RuntimeError, match="OutcomeAccessError"):
        for i in (1, 2):
            pipeline._marker(cfg, 4, f"patient-00{i}").unlink()
        pipeline.run_stage(4, cfg, resume=True)


def test_unknown_settings_are_refused(tmp_configs):
    f = tmp_configs / "viking.yaml"
    f.write_text(f.read_text() + "\nstats: {alpah: 0.1}\n")
    with pytest.raises(ConfigError):
        Config.load(f)
