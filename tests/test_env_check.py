"""scripts/env_check.py: says whether this Python can run the pipeline (3.9+, 64-bit)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("env_check", REPO / "scripts" / "env_check.py")
assert _spec is not None and _spec.loader is not None
env_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(env_check)


def test_this_python_is_suitable(capsys):
    assert env_check.suitability() == []
    assert env_check.main() == 0
    assert "OK for the pipeline" in capsys.readouterr().out


def test_old_or_32bit_python_is_reported(monkeypatch, capsys):
    monkeypatch.setattr(sys, "version_info", (3, 8, 10, "final", 0))
    monkeypatch.setattr(sys, "maxsize", 2**31 - 1)
    problems = env_check.suitability()
    assert len(problems) == 2 and "too old" in problems[0] and "32-bit" in problems[1]
    assert env_check.main() == 1
    assert capsys.readouterr().out.count("NOT SUITABLE") == 2


def test_missing_required_package_is_reported(monkeypatch, capsys):
    monkeypatch.setattr(env_check, "REQUIRED", ("numpy", "no_such_package"))
    assert env_check.main() == 1
    assert "no_such_package" in capsys.readouterr().out
