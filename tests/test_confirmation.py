import json

import pytest

from eegtda.config import Config
from eegtda.decisions import DecisionNotLocked
from eegtda.paths import Paths
from eegtda.stats.confirmation import ConfirmationAlreadyRun, ConfirmationGuard, config_fingerprint


def _lock_everything(cfg: Config) -> None:
    for name in cfg.decisions.names:
        cfg.decisions.lock(name, 1, "test")


def test_refuses_until_all_locked(cfg: Config):
    guard = ConfirmationGuard(Paths.from_config(cfg).confirmation_lock)
    with pytest.raises(DecisionNotLocked):
        guard.acquire(cfg.decisions, config_fingerprint(cfg))
    assert not guard.lock_path.exists()


def test_runs_once(cfg: Config):
    _lock_everything(cfg)
    guard = ConfirmationGuard(Paths.from_config(cfg).confirmation_lock)
    guard.acquire(cfg.decisions, config_fingerprint(cfg))
    assert json.loads(guard.lock_path.read_text())["status"] == "started"
    with pytest.raises(ConfirmationAlreadyRun):
        guard.acquire(cfg.decisions, config_fingerprint(cfg))
    guard.mark_completed()
    assert json.loads(guard.lock_path.read_text())["status"] == "completed"
    with pytest.raises(ConfirmationAlreadyRun):
        guard.acquire(cfg.decisions, config_fingerprint(cfg))


def test_fingerprint_is_stable_and_tracks_locks(cfg: Config):
    before = config_fingerprint(cfg)
    assert before == config_fingerprint(cfg)
    cfg.decisions.lock("band", "delta", "pilot")
    assert config_fingerprint(cfg) != before
