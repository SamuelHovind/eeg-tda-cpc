"""Typed, strict configuration loaded from YAML (configs/default.yaml, configs/viking.yaml)."""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, TypeVar

import yaml

T = TypeVar("T")


class ConfigError(ValueError):
    """Raised for unknown or missing configuration keys."""


@dataclass(frozen=True)
class ProjectCfg:
    name: str
    seed: int


@dataclass(frozen=True)
class PathsCfg:
    interim_dir: str
    processed_dir: str
    results_dir: str


@dataclass(frozen=True)
class DatasetCfg:
    metadata_csv: Optional[str]  # noqa: UP045 (_build evaluates hints; "X | None" fails on 3.9)
    columns: dict[str, str]
    channel_aliases: dict[str, str]
    non_eeg_labels: list[str]
    data_dir: Optional[str] = None  # noqa: UP045 - folder of the EDF/JSON files, if not metadata.csv's


@dataclass(frozen=True)
class CohortCfg:
    analysis_days: list[int]  # days_from_arrest values that are analysed
    max_problem_share: float  # Stage 0 leaves out unusable rows/files and stops above this share


@dataclass(frozen=True)
class PreprocessingCfg:
    target_sfreq_hz: float
    bandpass_hz: list[float]
    notch_hz: list[float]
    reference: str  # average | laplacian


@dataclass(frozen=True)
class ArtifactCfg:
    flatline_max_uv: float
    extreme_amplitude_uv: float
    high_freq_power_ratio: float
    mains_power_ratio: float
    mains_min_uv: float  # weaker mains noise never counts: the notch removes it


@dataclass(frozen=True)
class BackgroundCfg:
    suppression_threshold_uv: float
    suppression_min_duration_s: float
    local_window_s: float  # span over which peak-to-peak amplitude is measured
    channel_percentile: float  # share of the 18 neighbour differences (%) that must be below it


@dataclass(frozen=True)
class WindowsCfg:
    length_s: float
    sub_epoch_s: float
    overlap: float
    min_clean_fraction: float
    artifact: ArtifactCfg
    background: BackgroundCfg


@dataclass(frozen=True)
class ConnectivityCfg:
    band_hz: list[float]
    delta_hz: list[float]
    delta_piece_s: float
    subbands_hz: dict[str, list[float]]  # [lo, hi) Hz inside band_hz
    block: int  # sub-epochs per sign-flip block
    n_surrogates: int


@dataclass(frozen=True)
class DelayCfg:
    """Loops of the signal over time (topology/one_electrode.py, topology/delay.py)."""

    segment_s: float
    dim: int  # coordinates per electrode
    one_electrode_points: int
    one_electrode_segments: int  # per half, evenly spread
    one_electrode_surrogates: int  # per segment
    n_points: int  # points per cloud of all 19 electrodes (reported only)
    quantile: float  # radius of the reported one-level count
    min_segments: int  # clean segments needed in each half of the recording


@dataclass(frozen=True)
class StatsCfg:
    alpha: float
    n_bootstrap: int
    min_stratum_size: int  # smaller permutation strata (sex x channel layout) are pooled
    n_splits: int  # cross-validation for the AUROCs
    n_repeats: int


@dataclass(frozen=True)
class Config:
    project: ProjectCfg
    paths: PathsCfg
    dataset: DatasetCfg
    cohort: CohortCfg
    preprocessing: PreprocessingCfg
    windows: WindowsCfg
    connectivity: ConnectivityCfg
    delay: DelayCfg
    stats: StatsCfg
    root: Path = field(default=Path("."))
    analysis_minutes: Optional[int] = None  # noqa: UP045 - chosen by rule after Stage 2 (study.py)
    limit: Optional[int] = None  # noqa: UP045 - only this many patients, for a test (study.py --limit)

    @classmethod
    def load(cls, path: str | Path = "configs/viking.yaml") -> Config:
        """`root`, which relative output folders refer to, is the parent of the config's folder."""
        path = Path(path).resolve()
        return _build(cls, {**_read_yaml(path), "root": path.parent.parent}, "config")


def _read_yaml(path: Path) -> dict[str, Any]:
    """A config file; `extends: other.yaml` (same folder) fills in every key it does not set."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = data.pop("extends", None)
    return _merge(_read_yaml(path.parent / base), data) if base else data


def _merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        both = isinstance(v, Mapping) and isinstance(out.get(k), Mapping)
        out[k] = _merge(out[k], v) if both else v
    return out


def _build(cls: type[T], data: Mapping[str, Any], where: str) -> T:
    """Recursively build a (frozen) dataclass from a mapping; strict on unknown/missing keys."""
    hints = typing.get_type_hints(cls)
    fields = dataclasses.fields(cls)  # type: ignore[arg-type]
    unknown = set(data) - {f.name for f in fields}
    if unknown:
        raise ConfigError(f"Unknown key(s) in {where}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for f in fields:
        if f.name in data:
            value = data[f.name]
            hint = hints[f.name]
            if dataclasses.is_dataclass(hint) and isinstance(value, Mapping):
                value = _build(typing.cast("type[Any]", hint), value, f"{where}.{f.name}")
            kwargs[f.name] = value
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise ConfigError(f"Missing required key: {where}.{f.name}")
    return cls(**kwargs)
