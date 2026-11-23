from pathlib import Path

import yaml

from eegtda.cli import main


def test_stages_listing(capsys):
    assert main(["stages"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 13
    assert "reliability_pilot" in lines[4]


def test_decisions_status(tmp_configs: Path, capsys):
    assert main(["decisions", "status", "--config", str(tmp_configs / "default.yaml")]) == 0
    out = capsys.readouterr().out
    assert "window_length_s" in out and "unlocked" in out


def test_decisions_lock_roundtrip(tmp_configs: Path):
    cfgpath = str(tmp_configs / "default.yaml")
    rc = main(
        ["decisions", "lock", "recurrence_lags_min", "[1, 5]", "--rationale", "pilot", "--config", cfgpath]
    )
    assert rc == 0
    locked = yaml.safe_load((tmp_configs / "decisions.locked.yaml").read_text())
    assert locked["recurrence_lags_min"]["value"] == [1, 5]
    assert locked["recurrence_lags_min"]["rationale"] == "pilot"
