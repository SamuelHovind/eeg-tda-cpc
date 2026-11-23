import pytest

from eegtda.cohort.metadata import load_outcomes
from eegtda.utils.outcome_guard import (
    OutcomeAccessError,
    is_outcome_blind,
    outcome_blind,
)


def test_guard_context(cfg):
    assert not is_outcome_blind()
    with outcome_blind():
        assert is_outcome_blind()
        with pytest.raises(OutcomeAccessError):
            load_outcomes(cfg)
    assert not is_outcome_blind()
    with pytest.raises(FileNotFoundError):  # allowed outside the guard (table not built yet)
        load_outcomes(cfg)


def test_guard_resets_on_exception():
    with pytest.raises(RuntimeError), outcome_blind():
        raise RuntimeError("boom")
    assert not is_outcome_blind()
