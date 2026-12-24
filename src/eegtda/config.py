"""Typed, strict configuration loaded from YAML (configs/default.yaml + configs/decisions.yaml)."""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, TypeVar

import yaml

from eegtda.decisions import Decisions

T = TypeVar("T")


class ConfigError(ValueError):
    """Raised for unknown or missing configuration keys."""


@dataclass(frozen=True)
class ProjectCfg:
    name: str
    seed: int


@dataclass(frozen=True)
class PathsCfg:
    raw_dir: str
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
class SplitCfg:
    strategy: str
    discovery_fraction: float = 0.5


@dataclass(frozen=True)
class PilotSelectionCfg:
    n_patients: int


@dataclass(frozen=True)
class CohortCfg:
    analysis_days: list[int]  # days_from_arrest values that are analysed (decided: days 1-2)
    split: SplitCfg
    pilot: PilotSelectionCfg
    max_problem_share: float = 0.05  # Stage 0 leaves out unusable rows/files and stops above this share


@dataclass(frozen=True)
class PreprocessingCfg:
    target_sfreq_hz: float
    bandpass_hz: list[float]
    mains_hz: float
    # Both mains frequencies are notched: metadata.csv has no site column, so 50 vs 60 Hz is unknown.
    # Neither lies inside the analysis band, so this only removes interference from amplitude measures.
    notch_hz: list[float] = field(default_factory=lambda: [50.0, 60.0])


@dataclass(frozen=True)
class ArtifactCfg:
    flatline_max_uv: float
    extreme_amplitude_uv: float
    high_freq_power_ratio: float
    mains_power_ratio: float


@dataclass(frozen=True)
class BackgroundCfg:
    suppression_threshold_uv: float
    suppression_min_duration_s: float
    # All proposed, automated and unreviewed; fractions refer to the share of a window in suppression.
    local_window_s: float = 0.25  # span over which peak-to-peak amplitude is measured
    burst_min_duration_s: float = 0.1  # a non-suppressed stretch shorter than this is not a burst
    discontinuous_fraction_min: float = 0.1
    burst_suppression_fraction_min: float = 0.5
    burst_min_count: int = 2  # bursts needed for "alternating" burst-suppression
    suppressed_fraction_min: float = 0.9


@dataclass(frozen=True)
class WindowsCfg:
    artifact: ArtifactCfg
    background: BackgroundCfg


@dataclass(frozen=True)
class ConnectivityCfg:
    estimator: str
    taper: str
    bands_hz: dict[str, list[float]]
    n_surrogates: int  # within-window surrogate null per primary-band 60 s window (0 = off)
    surrogate_method: str = "signflip"  # signflip | shift (connectivity/surrogate_null.py)
    surrogate_block_s: float = 12.0  # sign-flip block length in seconds (surrogate_null.block_for)
    # Milestone 1 pooled patient network (connectivity/pooled.py, 2026-12-21)
    pooled: bool = True
    pooled_block: int = 8  # sub-epochs per balanced sign-flip block (m1_calibration_sim.py)
    pooled_n_surrogates: int = 100
    pooled_subbands: dict[str, list[float]] = field(
        default_factory=lambda: {"theta": [4.0, 8.0], "alpha": [8.0, 13.0]})  # [lo, hi) Hz


@dataclass(frozen=True)
class TopologyCfg:
    maxdim: int
    coeff: int
    normalize: str
    rank_null_orders: int  # random edge orders for the v2 rank-filtration null (computed once)
    perm_null_orders: int  # shuffles per edge vector for the residual_perm (own) null
    static_surrogate_draws: int  # patient-mean surrogate draws for the static surrogate null
    # window-mean readouts use all usable windows (2026-12-14), at most max_windows (seeded random
    # subset beyond it; None = no cap); the patient-mean (static) readouts keep the fixed
    # analysis_minutes subset
    max_windows: Optional[int] = 60  # noqa: UP045 (hints are evaluated; "X | None" fails on 3.9)
    surrogate_null_vectors: int = 400  # pooled surrogate vectors for the window-mean surrogate null
    # False: Stage 4 computes only the Milestone 1 readouts (topology/m1.py), not the 60 legacy
    # window-level candidates (much faster; the legacy Stage 7-9 then have nothing to read)
    legacy_candidates: bool = True


@dataclass(frozen=True)
class DelayCfg:
    """Delay-embedding loops, part 2 of Milestone 1 (topology/delay.py). Fixed before real data."""

    segment_s: float = 5.0
    dim: int = 7  # coordinates per electrode
    n_points: int = 300  # points per cloud of all 19 electrodes (reported only)
    quantile: float = 0.10  # radius of the reported one-level count
    n_surrogates: int = 0  # not used since 2026-12-24; kept so that older config files load
    # judged: one electrode at a time, minus linear surrogates (topology/one_electrode.py)
    one_electrode_points: int = 150
    one_electrode_segments: int = 20  # per half, evenly spread
    one_electrode_surrogates: int = 2  # per segment
    min_segments: int = 12  # clean segments needed in each half of the recording


@dataclass(frozen=True)
class PilotTestsCfg:
    """Stage 7 settings (outcome-blind pilot tests). Defaults keep older local configs loadable."""

    # null calibration (pilot/null_calibration.py): surrogates fed in as data
    calibration_draws_per_window: int = 10  # surrogate draws per window, fixed-null rankings
    calibration_perm_draws_per_window: int = 2  # the same for residual_perm (own shuffle null)
    calibration_static_draws: int = 10  # pseudo patient means per patient, fixed-null rankings
    calibration_static_perm_draws: int = 5  # the same for residual_perm
    # planted-loop sensitivity (pilot/planted.py): a chordless 4-electrode ring added to real windows
    planted_strengths_sd: list[float] = field(default_factory=lambda: [1.0, 2.0, 4.0, 6.0])
    planted_windows_per_patient: int = 2  # per strength, for the per-window readouts
    planted_surrogate_vectors: int = 80  # surrogate vectors per patient for the surrogate-null planting


@dataclass(frozen=True)
class SimulationCfg:
    n_patients: int
    state_switching: bool


@dataclass(frozen=True)
class ValidationCfg:
    n_surrogates_per_segment: int
    gaussian_null_draws: int
    simulation: SimulationCfg


@dataclass(frozen=True)
class ClassificationCfg:
    models: list[str]  # logistic | linear_svm | rbf_svm
    n_splits: int  # outer folds (patient-level, stratified)
    n_repeats: int  # repeated CV; out-of-fold scores are averaged over repeats
    inner_splits: int  # inner folds for hyperparameter selection
    n_pca_grid: list[int]  # candidate numbers of landscape PCs (chosen in the inner loop)
    n_null: int  # shuffled-topology null repetitions for the paired AUROC gain
    specificity: float  # descriptive sensitivity-at-specificity readout (secondary)


@dataclass(frozen=True)
class StatsCfg:
    n_permutations: int
    n_bootstrap: int  # resampling of curve means / AUROCs
    n_bootstrap_models: (
        int  # bootstrap with model REFITS (incremental value): ~1-2 s per ordinal fit at n=2000
    )
    alpha: float
    multiplicity: str
    strata: list[str]  # permutation strata: patient columns (e.g. sex) and/or layout_id
    min_stratum_size: int  # smaller strata are pooled into one
    classification: ClassificationCfg  # v2 uses n_splits / n_repeats for the out-of-fold AUROC
    # pipeline v2 (defaults, so configs written before them still load)
    min_group_n_contrast: int = 30  # a binary sensitivity contrast runs only if both groups reach it
    suppression_max: float = 0.5  # decision analysis_population: non_suppressed = bm_suppression below
    lr_method: str = "asymptotic"  # asymptotic | permutation (incremental LR; Stage 8 decides)
    n_permutations_lr: int = 1000  # refits for the permutation LR
    alternative_runs: dict = field(default_factory=dict)  # name -> processed/topology folder of a
    # separate Stages 1-4 run (e.g. Laplacian reference, 16 minutes): its primary readout replaces ours
    # signal-quality handling (project note on the independent critique, 2026-12-14)
    snr_adjusters: list = field(default_factory=lambda: ["nu_edge_reliability", "bm_amplitude"])
    # columns entered in the incremental model's M0 as restricted cubic splines (a bm_ column's
    # linear term is already a comparator, so only its non-linear terms are added)
    spline_knots: int = 4  # knots per adjuster (Harrell's quantiles 5/35/65/95 %)
    matching_draws: int = 10  # noise draws per capped patient (reliability-capped sensitivity); 0 = off
    matching_perm_orders: int = 20  # residual_perm shuffle null per window inside the matching
    matching_null_vectors: int = 40  # surrogate vectors per draw for the matched surrogate null


@dataclass(frozen=True)
class MapperCfg:
    lens: str
    lens_n_components: int
    cover_n_cubes: list[int]
    cover_overlap: list[float]
    clusterer: str
    windows_per_patient: int
    variants: list[str]
    compare_with: str


@dataclass(frozen=True)
class InterpretationCfg:
    windows_per_group: int  # driver windows described per group (no human review)


@dataclass(frozen=True)
class Config:
    project: ProjectCfg
    paths: PathsCfg
    dataset: DatasetCfg
    cohort: CohortCfg
    preprocessing: PreprocessingCfg
    windows: WindowsCfg
    connectivity: ConnectivityCfg
    topology: TopologyCfg
    validation: ValidationCfg
    stats: StatsCfg
    mapper: MapperCfg
    interpretation: InterpretationCfg
    pilot_tests: PilotTestsCfg = field(default_factory=PilotTestsCfg)
    delay: DelayCfg = field(default_factory=DelayCfg)
    root: Path = field(default=Path("."))
    decisions: Decisions = field(default=None)  # type: ignore[assignment]  # set in load()

    @classmethod
    def load(
        cls,
        path: str | Path = "configs/default.yaml",
        decisions_path: str | Path | None = None,
        locked_path: str | Path | None = None,
        root: str | Path | None = None,
        allow_proposed: bool = False,
    ) -> Config:
        """Load config + decisions. `root` defaults to the parent of the config's directory."""
        path = Path(path).resolve()
        root_dir = Path(root).resolve() if root else path.parent.parent
        data = _read_yaml(path)
        cfg = _build(cls, {**data, "root": root_dir}, "config")
        decisions = Decisions(
            Path(decisions_path) if decisions_path else path.parent / "decisions.yaml",
            Path(locked_path) if locked_path else path.parent / "decisions.locked.yaml",
            allow_proposed=allow_proposed,
        )
        return dataclasses.replace(cfg, decisions=decisions)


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
