"""Registry of design decisions that must be locked before the confirmation run.

Spec lives in configs/decisions.yaml (options + `proposed` defaults). Locks are recorded in
configs/decisions.locked.yaml (an audit trail you commit). Stages declare which decisions they
need; the orchestrator refuses to run them until those are locked (or --allow-proposed is set,
which is for pilot/dev runs only).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


class DecisionNotLocked(RuntimeError):
    """A stage needs a decision that has not been locked."""


class DecisionAlreadyLocked(RuntimeError):
    """Locks are final. Changing one means creating a new, documented analysis version."""


@dataclass
class Decisions:
    spec_path: Path
    locked_path: Path
    allow_proposed: bool = False
    _overrides: dict[str, Any] = field(default_factory=dict, repr=False)
    _spec: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)
    _locked: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.spec_path = Path(self.spec_path)
        self.locked_path = Path(self.locked_path)
        self.reload()

    # -- I/O ---------------------------------------------------------------------------------
    def reload(self) -> None:
        self._spec = yaml.safe_load(self.spec_path.read_text(encoding="utf-8")) or {}
        self._locked = (
            yaml.safe_load(self.locked_path.read_text(encoding="utf-8")) if self.locked_path.exists() else {}
        ) or {}

    def _save_locked(self) -> None:
        header = "# Audit trail of locked decisions. Written by `eegtda decisions lock`.\n"
        self.locked_path.write_text(header + yaml.safe_dump(self._locked, sort_keys=False), encoding="utf-8")

    # -- queries -----------------------------------------------------------------------------
    @property
    def names(self) -> list[str]:
        return list(self._spec)

    def stage_of(self, name: str) -> int:
        return int(self._spec[name]["stage"])

    def options(self, name: str) -> list[Any]:
        """Candidate values listed in the spec (used by the pilot grid)."""
        return list(self._spec[name].get("options", []))

    def is_locked(self, name: str) -> bool:
        return name in self._locked

    def get(self, name: str) -> Any:
        """Locked value; else an explicit override; else the proposal if allow_proposed."""
        if name not in self._spec:
            raise KeyError(f"Unknown decision: {name!r}")
        if name in self._overrides:
            return self._overrides[name]
        if self.is_locked(name):
            return self._locked[name]["value"]
        proposed = self._spec[name].get("proposed")
        if self.allow_proposed and proposed is not None:
            return proposed
        raise DecisionNotLocked(
            f"Decision {name!r} (stage {self.stage_of(name)}) is not locked. "
            "Lock it with `eegtda decisions lock`, or run a pilot with --allow-proposed."
        )

    def assert_available(self, names: tuple[str, ...] | list[str]) -> None:
        """Check that every named decision resolves to a value (locked, overridden, or -- only
        with allow_proposed -- proposed). Used by the orchestrator before running a stage."""
        missing = []
        for n in names:
            if n not in self._spec:
                raise KeyError(f"Unknown decision: {n!r}")
            if n in self._overrides or self.is_locked(n):
                continue
            if self.allow_proposed and self._spec[n].get("proposed") is not None:
                continue
            missing.append(n)
        if missing:
            raise DecisionNotLocked(
                f"Not locked (and no usable proposal): {missing}. "
                "Lock with `eegtda decisions lock`, or use --allow-proposed for pilot runs."
            )

    def assert_all_locked(self) -> None:
        """Hard gate before confirmation: every decision must be locked; proposals don't count."""
        missing = [n for n in self._spec if not self.is_locked(n)]
        if missing:
            raise DecisionNotLocked(f"Cannot confirm; unlocked decisions: {missing}")

    def status(self) -> list[dict[str, Any]]:
        rows = []
        for name, spec in self._spec.items():
            rows.append(
                {
                    "name": name,
                    "stage": spec["stage"],
                    "locked": self.is_locked(name),
                    "value": self._locked[name]["value"] if self.is_locked(name) else None,
                    "proposed": spec.get("proposed"),
                }
            )
        return rows

    # -- mutation ----------------------------------------------------------------------------
    def lock(self, name: str, value: Any, rationale: str, now: datetime | None = None) -> None:
        if name not in self._spec:
            raise KeyError(f"Unknown decision: {name!r}")
        if self.is_locked(name):
            raise DecisionAlreadyLocked(f"{name!r} is already locked.")
        if not rationale.strip():
            raise ValueError("A rationale is required to lock a decision.")
        stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
        self._locked[name] = {"value": value, "locked_at": stamp, "rationale": rationale}
        self._save_locked()

    def override(self, **values: Any) -> Decisions:
        """Return a copy with temporary values (e.g. pilot grids over candidate window lengths).

        Overrides are never written to disk and are rejected for already-locked decisions.
        """
        for name in values:
            if name not in self._spec:
                raise KeyError(f"Unknown decision: {name!r}")
            if self.is_locked(name):
                raise DecisionAlreadyLocked(f"Cannot override locked decision {name!r}.")
        new = copy.copy(self)
        new._overrides = {**self._overrides, **values}
        return new
