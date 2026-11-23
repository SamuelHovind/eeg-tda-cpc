"""Structural outcome-blindness.

Stages flagged `outcome_blind` run inside `with outcome_blind():`. Any attempt to read the
outcome-linked table inside that context raises OutcomeAccessError. This makes the pilot
(Stages 4-5, 10) and all feature extraction (Stages 1-9) incapable of peeking at CPC.
"""

from __future__ import annotations

import contextvars
from collections.abc import Iterator
from contextlib import contextmanager

_blind: contextvars.ContextVar[bool] = contextvars.ContextVar("outcome_blind", default=False)


class OutcomeAccessError(RuntimeError):
    """Outcome-linked data was requested inside an outcome-blind stage."""


@contextmanager
def outcome_blind() -> Iterator[None]:
    token = _blind.set(True)
    try:
        yield
    finally:
        _blind.reset(token)


def is_outcome_blind() -> bool:
    return _blind.get()


def assert_outcome_access_allowed(what: str = "outcome data") -> None:
    if _blind.get():
        raise OutcomeAccessError(f"Refusing to read {what} inside an outcome-blind stage.")
