import importlib

import pytest

from eegtda import pipeline
from eegtda.config import Config
from eegtda.decisions import DecisionNotLocked
from eegtda.utils.outcome_guard import OutcomeAccessError, assert_outcome_access_allowed


def test_stage_ids_are_0_to_12():
    assert [s.id for s in pipeline.STAGES] == list(range(13))


def test_every_stage_entry_exists():
    for s in pipeline.STAGES:
        mod = importlib.import_module(s.module)
        assert callable(getattr(mod, s.entry)), (s.id, s.module, s.entry)


def test_required_decisions_exist(cfg: Config):
    known = set(cfg.decisions.names)
    for s in pipeline.STAGES:
        assert set(s.requires) <= known, (s.id, set(s.requires) - known)


def test_every_decision_belongs_to_a_stage_that_exists(cfg: Config):
    stage_ids = {s.id for s in pipeline.STAGES}
    assert {cfg.decisions.stage_of(n) for n in cfg.decisions.names} <= stage_ids


def test_stage_refuses_without_locked_decisions(cfg: Config):
    with pytest.raises(DecisionNotLocked):
        pipeline.run_stage(6, cfg)


def test_blind_stages_cannot_read_outcomes(cfg: Config, monkeypatch):
    monkeypatch.setattr(
        pipeline, "resolve", lambda stage: lambda cfg, patient_id=None: assert_outcome_access_allowed()
    )
    with pytest.raises(OutcomeAccessError):
        pipeline.run_stage(4, cfg)  # reliability pilot: outcome-blind
    pipeline.run_stage(12, cfg)  # interpretation: outcome-linked, allowed


def test_per_patient_fan_out(cfg_pilot: Config, monkeypatch):
    calls: list[str | None] = []
    monkeypatch.setattr(
        pipeline, "resolve", lambda stage: lambda cfg, patient_id=None: calls.append(patient_id)
    )
    monkeypatch.setattr("eegtda.cohort.split.load_patient_ids", lambda cfg, subset: ["a", "b", "c"])
    pipeline.run_stage(1, cfg_pilot)
    assert calls == ["a", "b", "c"]
    calls.clear()
    pipeline.run_stage(1, cfg_pilot, patient_id="b")
    assert calls == ["b"]
    calls.clear()
    pipeline.run_stage(4, cfg_pilot)  # global stage runs once
    assert calls == [None]
