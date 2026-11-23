"""Stage 11 entry points (global, outcome-linked).

Discovery fits what must be frozen (block scales, landscape PCA) and writes its results under
``results/stats/discovery``. Confirmation loads the frozen features and runs the same analysis once
under the confirmation guard, writing ``results/stats/confirmation``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from eegtda.cohort.split import Subset
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.stats.analysis import (
    AnalysisSettings,
    frozen_path,
    get_frozen,
    run_analysis,
    scheme_outcome,
)
from eegtda.stats.confirmation import ConfirmationGuard, config_fingerprint
from eegtda.stats.figures import plot_group_curves
from eegtda.stats.frozen import FrozenFeatures
from eegtda.stats.inputs import StatsData, load_stats_data
from eegtda.stats.secondary import temporal_endpoint_test
from eegtda.stats.sensitivity import run_sensitivities
from eegtda.utils.logging import get_logger

log = get_logger("stats")


def settings_from_config(cfg: Config) -> AnalysisSettings:
    d = cfg.decisions
    weights = {k: float(v) for k, v in d.get("h0_h1_weighting").items()}
    return AnalysisSettings(
        outcome_scheme=d.get("outcome_coding"),
        weights=weights,
        n_components=int(d.get("landscape_n_components")),
        n_permutations=cfg.stats.n_permutations,
        n_bootstrap=cfg.stats.n_bootstrap,
        n_bootstrap_models=cfg.stats.n_bootstrap_models,
        alpha=cfg.stats.alpha,
        classification=cfg.stats.classification,
        seed=cfg.project.seed,
    )


class _Encoder(json.JSONEncoder):
    def default(self, o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def analyse(
    data: StatsData, settings: AnalysisSettings, out_dir: Path, fit: bool, n_jobs: int = 1
) -> dict[str, Any]:
    """Everything Stage 11 reports, on `data`, into `out_dir` (results.json + figures)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_dir = out_dir.parent / "discovery"  # confirmation reads what discovery froze
    frozen = get_frozen(data, settings, "norm", "", frozen_dir, fit)
    results, arrays = run_analysis(data, settings, frozen, n_jobs=n_jobs)
    results["data"] = {**data.meta, "n_loaded": int(data.n)}

    figures = []
    for key, entry in arrays.items():
        if isinstance(entry, dict) and "bands" in entry:
            for level in range(entry["bands"]["CPC 1"]["mean"].shape[0]):
                figures.append(str(plot_group_curves(arrays, key, out_dir / "figures" / f"{key}_level{level + 1}.png", level)))
    results["figures"] = figures

    results["sensitivities"] = run_sensitivities(data, settings, frozen_dir, fit, n_jobs=n_jobs)
    if data.temporal is not None:
        y, mask = scheme_outcome(data, settings.outcome_scheme)
        d = data.select(mask)
        results["secondary_temporal"] = temporal_endpoint_test(
            d.temporal, y, d.benchmarks, d.covariates, settings.ordinal, settings.alpha
        )
    else:
        results["secondary_temporal"] = {"available": False, "reason": "Stage 8 outputs missing"}

    (out_dir / "results.json").write_text(json.dumps(results, indent=2, cls=_Encoder))
    log.info("Stage 11 results written to %s", out_dir)
    return results


def _locked_analysis(cfg: Config, subset: Subset, fit: bool) -> None:
    paths = Paths.from_config(cfg)
    data = load_stats_data(cfg, subset)
    log.info("Stage 11 on %d %s patients (%s)", data.n, subset, data.meta)
    analyse(data, settings_from_config(cfg), paths.stats_dir / subset, fit)


def run_discovery(cfg: Config, patient_id: str | None = None) -> None:
    """Fix every remaining choice (weighting, number of PCs, covariates) on DISCOVERY data, freeze
    the block scales and landscape PCA, then lock the decisions with `eegtda decisions lock`."""
    _locked_analysis(cfg, "discovery", fit=True)


def run_confirmation(cfg: Config) -> None:
    """Run the locked analysis once on the confirmation subset with the frozen discovery features."""
    paths = Paths.from_config(cfg)
    # preflight BEFORE the one-shot lock is taken: a missing discovery artefact must not burn it
    FrozenFeatures.load(frozen_path(paths.stats_dir / "discovery", "norm", ""))
    guard = ConfirmationGuard(paths.confirmation_lock)
    guard.acquire(cfg.decisions, config_fingerprint(cfg))
    _locked_analysis(cfg, "confirmation", fit=False)
    guard.mark_completed()
