from pathlib import Path

import yaml

from eegtda.cli import main


def test_stages_listing(capsys):
    assert main(["stages"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 11 + 3  # 11 stages under 3 phase headings, in run order
    headings = [ln for ln in lines if not ln.startswith(" ")]
    assert [h.split()[0] for h in headings] == ["A_secure_blind", "B_outside", "C_secure_outcome"]
    ids = [int(ln.split()[0]) for ln in lines if ln.startswith(" ")]
    assert ids == list(range(11))
    assert "pilot_diagnostics" in lines[8] and "statistics" in lines[12]


def test_decisions_status(tmp_configs: Path, capsys):
    assert main(["decisions", "status", "--config", str(tmp_configs / "default.yaml")]) == 0
    out = capsys.readouterr().out
    assert "window_length_s" in out and "unlocked" in out


def test_decisions_lock_roundtrip(tmp_configs: Path):
    cfgpath = str(tmp_configs / "default.yaml")
    rc = main(
        ["decisions", "lock", "persistent_laplacian_pairs", "[[0.3, 0.4]]", "--rationale", "pilot", "--config", cfgpath]
    )
    assert rc == 0
    locked = yaml.safe_load((tmp_configs / "decisions.locked.yaml").read_text())
    assert locked["persistent_laplacian_pairs"]["value"] == [[0.3, 0.4]]
    assert locked["persistent_laplacian_pairs"]["rationale"] == "pilot"
