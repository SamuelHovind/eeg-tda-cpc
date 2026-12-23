from pathlib import Path

import pytest
import yaml

from eegtda.config import Config, ConfigError


def test_default_config_loads(cfg: Config, tmp_path: Path):
    assert cfg.project.name == "eeg-tda-cpc"
    assert cfg.topology.maxdim == 1
    assert cfg.cohort.split.strategy == "stratified_random"  # no site column in metadata.csv
    assert cfg.dataset.metadata_csv is None  # set locally; never committed
    assert cfg.dataset.columns["cpc"] == "cpc_discharge"
    assert cfg.dataset.channel_aliases["T3"] == "T7"
    assert cfg.connectivity.bands_hz["theta_alpha"] == [4.0, 13.0]
    assert cfg.root == tmp_path.resolve()


def test_unknown_key_rejected(tmp_configs: Path):
    path = tmp_configs / "default.yaml"
    data = yaml.safe_load(path.read_text())
    data["topology"]["typo_key"] = 1
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError, match="typo_key"):
        Config.load(path)


def test_missing_key_rejected(tmp_configs: Path):
    path = tmp_configs / "default.yaml"
    data = yaml.safe_load(path.read_text())
    del data["stats"]["alpha"]
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError, match="alpha"):
        Config.load(path)


def test_extends_fills_in_the_other_file(tmp_configs):
    (tmp_configs / "mine.yaml").write_text("extends: default.yaml\ntopology: {legacy_candidates: false}\n")
    a, b = Config.load(tmp_configs / "default.yaml"), Config.load(tmp_configs / "mine.yaml")
    assert not b.topology.legacy_candidates and b.topology.maxdim == a.topology.maxdim
    assert b.windows == a.windows and b.root == a.root


def test_config_types_can_be_evaluated_on_python_39():
    """_build evaluates the type hints, so "X | None" in a config class crashes Python 3.9 at load."""
    import dataclasses as dc

    from eegtda import config

    classes = [c for c in vars(config).values() if isinstance(c, type) and dc.is_dataclass(c)]
    assert len(classes) > 10
    assert not [f"{c.__name__}.{f.name}" for c in classes for f in dc.fields(c) if "|" in str(f.type)]
