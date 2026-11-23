"""One-shot confirmation guard.

The locked analysis is run ONCE on the confirmation subset. The guard (a) refuses unless every
decision is locked and (b) refuses a second run by creating a lock file atomically.
If an attempt crashes before producing any result, inspect it, remove the lock by hand and
document why: that is a deliberate, visible act, not a silent retry.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from eegtda.config import Config
from eegtda.decisions import Decisions


class ConfirmationAlreadyRun(RuntimeError):
    """The confirmation lock exists."""


def config_fingerprint(cfg: Config) -> str:
    """Hash of the configuration + locked decisions, stored in the lock for the audit trail."""
    body = dataclasses.asdict(dataclasses.replace(cfg, decisions=None))  # type: ignore[arg-type]
    payload = json.dumps(
        {"config": body, "locked": cfg.decisions._locked}, sort_keys=True, default=str
    )
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class ConfirmationGuard:
    lock_path: Path

    def acquire(self, decisions: Decisions, fingerprint: str) -> None:
        decisions.assert_all_locked()
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "status": "started",
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "fingerprint": fingerprint,
        }
        try:
            with open(self.lock_path, "x") as fh:  # atomic: fails if it already exists
                json.dump(record, fh, indent=2)
        except FileExistsError as exc:
            prior = json.loads(self.lock_path.read_text())
            raise ConfirmationAlreadyRun(
                f"Confirmation already {prior.get('status')} at {prior.get('started_at')}. "
                f"See {self.lock_path}."
            ) from exc

    def mark_completed(self) -> None:
        record = json.loads(self.lock_path.read_text())
        record.update(
            status="completed", completed_at=datetime.now(timezone.utc).isoformat(timespec="seconds")
        )
        self.lock_path.write_text(json.dumps(record, indent=2))
