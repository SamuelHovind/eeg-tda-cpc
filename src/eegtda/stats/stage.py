"""Stage 9 entry points (global, outcome-linked), pipeline v2.

    eegtda run 9 --config ...      discovery: stats/data.py -> stats/report.py on the discovery half
    eegtda confirm --config ...    confirmation, ONCE, with every decision locked

Each run writes results/stats/{discovery|confirmation}/results.json and plot_data.json (aggregates
only; `python -m eegtda.stats.export` masks them for leaving the secure side, `python -m
eegtda.plots stats <plot_data.json>` draws the core plots). Discovery also freezes what confirmation
must not refit: with comparator_reduction = pca90, the comparator principal components
(frozen_comparators.json). Confirmation checks the frozen files exist BEFORE it takes the one-shot
lock, so a missing artefact cannot spend it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.stats.confirmation import ConfirmationGuard, config_fingerprint
from eegtda.stats.data import load_analysis_data
from eegtda.stats.incremental import Reduction, fit_reduction
from eegtda.stats.report import analyse, population_mask
from eegtda.utils.logging import get_logger

log = get_logger("stats")
FROZEN = "frozen_comparators.json"


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return _plain(x.item())
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _reduction(cfg: Config, data, discovery_dir: Path, fit: bool) -> Reduction | None:  # noqa: ANN001
    if str(cfg.decisions.get("comparator_reduction")) != "pca90":
        return None
    f = discovery_dir / FROZEN
    if fit:
        main = data.select(
            population_mask(cfg, data, str(cfg.decisions.get("analysis_population")))
        )
        red = fit_reduction(main.comparators.to_numpy(dtype=float), list(main.comparators.columns))
        red.save(f)
        return red
    return Reduction.load(f)


def run_subset(cfg: Config, subset: str, fit_frozen: bool) -> dict:
    paths = Paths.from_config(cfg)
    out = paths.stats_dir / subset
    data = load_analysis_data(cfg, subset)
    log.info("Stage 9 on %d %s patients (primary readout %s)", data.n, subset, data.key)
    reduction = _reduction(cfg, data, paths.stats_dir / "discovery", fit_frozen)
    seed = int(
        np.random.SeedSequence([cfg.project.seed, 9, subset == "confirmation"]).generate_state(1)[0]
    )
    results, plot = analyse(cfg, data, subset, reduction, seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(_plain(results), indent=1), encoding="utf-8")
    (out / "plot_data.json").write_text(json.dumps(_plain(plot), indent=1), encoding="utf-8")
    log.info("Stage 9 %s: primary p = %.4g, incremental p = %.4g (%s mode) -> %s", subset,
             results["primary"]["p"], results["incremental"]["p"], results["mode"], out)  # fmt: skip
    return results


def run_discovery(cfg: Config, patient_id: str | None = None) -> None:
    """The analysis on the DISCOVERY half; freezes what confirmation reuses."""
    run_subset(cfg, "discovery", fit_frozen=True)


def run_confirmation(cfg: Config) -> None:
    """The locked analysis, once, on the confirmation half."""
    paths = Paths.from_config(cfg)
    if str(cfg.decisions.get("comparator_reduction")) == "pca90":
        Reduction.load(paths.stats_dir / "discovery" / FROZEN)  # before the lock: must exist
    guard = ConfirmationGuard(paths.confirmation_lock)
    guard.acquire(cfg.decisions, config_fingerprint(cfg))
    run_subset(cfg, "confirmation", fit_frozen=False)
    guard.mark_completed()
