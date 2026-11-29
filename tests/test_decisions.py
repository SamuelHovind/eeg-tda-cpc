import pytest

from eegtda.config import Config
from eegtda.decisions import DecisionAlreadyLocked, DecisionNotLocked, Decisions


def _with_unproposed(cfg: Config) -> Decisions:
    """The test's private decisions spec plus one decision that has no proposal."""
    d = cfg.decisions
    d.spec_path.write_text(
        d.spec_path.read_text() + "\nunproposed_example:\n  stage: 9\n  options: [a, b]\n"
    )
    d.reload()
    return d


def test_unlocked_get_raises(cfg: Config):
    with pytest.raises(DecisionNotLocked):
        cfg.decisions.get("window_length_s")


def test_allow_proposed(cfg_pilot: Config):
    assert cfg_pilot.decisions.get("window_length_s") == 60  # pipeline v2 proposal
    # decisions without a proposal still cannot be used
    with pytest.raises(DecisionNotLocked):
        _with_unproposed(cfg_pilot).get("unproposed_example")


def test_lock_persists_and_is_final(cfg: Config):
    d = cfg.decisions
    d.lock("window_length_s", 60, "split-half ratio lower at 60 s")
    assert d.get("window_length_s") == 60
    reloaded = Decisions(d.spec_path, d.locked_path)
    assert reloaded.is_locked("window_length_s")
    assert reloaded.get("window_length_s") == 60
    with pytest.raises(DecisionAlreadyLocked):
        d.lock("window_length_s", 30, "changed my mind")


def test_lock_requires_rationale(cfg: Config):
    with pytest.raises(ValueError):
        cfg.decisions.lock("band", "delta", "  ")


def test_unknown_decision(cfg: Config):
    with pytest.raises(KeyError):
        cfg.decisions.lock("not_a_decision", 1, "x")


def test_override_is_temporary_and_cannot_touch_locks(cfg: Config):
    d = cfg.decisions
    o = d.override(window_length_s=15)
    assert o.get("window_length_s") == 15
    with pytest.raises(DecisionNotLocked):
        d.get("window_length_s")  # original untouched
    d.lock("band", "delta", "pilot")
    with pytest.raises(DecisionAlreadyLocked):
        d.override(band="theta_alpha")


def test_assert_available(cfg: Config, cfg_pilot: Config):
    with pytest.raises(DecisionNotLocked):
        cfg.decisions.assert_available(["window_length_s"])
    cfg_pilot.decisions.assert_available(["window_length_s", "band"])  # proposals suffice
    with pytest.raises(DecisionNotLocked):
        _with_unproposed(cfg_pilot).assert_available(["unproposed_example"])  # no proposal


def test_assert_all_locked_ignores_proposals(cfg_pilot: Config):
    d = cfg_pilot.decisions
    with pytest.raises(DecisionNotLocked):
        d.assert_all_locked()
    for name in d.names:
        d.lock(name, 1, "test")
    d.assert_all_locked()


def test_status_rows(cfg: Config):
    rows = cfg.decisions.status()
    assert {r["name"] for r in rows} == set(cfg.decisions.names)
    assert all(not r["locked"] for r in rows)
