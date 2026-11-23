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
    assert cfg.pilot.reliability_ratio_floor is None  # must be pre-registered by the user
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
