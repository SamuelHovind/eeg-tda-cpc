"""The locked Stage 11 analysis, written against `StatsData` so it can run on the real cohort, on a
subset, or on synthetic data in tests.

Order of work (each block is reported separately, nothing is selected on the outcome):

1. Group comparison as WHOLES: mean landscapes / Betti curves per CPC group with patient-level
   bootstrap bands, and a simultaneous permutation test of where on the filtration scale curves
   covary with CPC (raw, and after removing what the benchmarks explain).
2. Primary shape test: one joint permutation test on scale-normalized H0 + H1 landscapes
   (H0 and H1 also separately), and the alternative ordered-logit model on frozen landscape PCs.
3. Incremental value: benchmarks-only vs benchmarks + landscape PCs.
4. Held-out classification benchmark (paired gain of combined over benchmarks-only).

The primary family for multiplicity (Holm) is `PRIMARY_FAMILY`: the joint landscape test and the
incremental-value likelihood-ratio test.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eegtda.config import ClassificationCfg
from eegtda.stats import classification as clf
from eegtda.stats.curves import (
    bootstrap_bands,
    curve_association_test,
    group_labels,
    holm,
)
from eegtda.stats.frozen import FrozenFeatures, combine_blocks, fit_block_scales, fit_projector
from eegtda.stats.incremental import incremental_value
from eegtda.stats.inputs import StatsData, curve_key
from eegtda.stats.outcome import encode_outcome
from eegtda.stats.primary import joint_landscape_test, ordinal_landscape_model
from eegtda.utils.compat import zip_strict

PRIMARY_FAMILY = ("joint_landscape", "incremental_value")
GROUPS = {
    "CPC 1": [1], "CPC 2": [2], "CPC 3": [3], "CPC 4": [4], "CPC 5": [5],
    "CPC 1-2": [1, 2], "CPC 3-5": [3, 4, 5],
}  # fmt: skip
BINARY_FOR_CLASSIFICATION = "1-2_vs_3-5"


@dataclass(frozen=True)
class AnalysisSettings:
    outcome_scheme: str  # locked `outcome_coding`
    weights: dict[str, float]  # locked `h0_h1_weighting`, e.g. {"h0": 1.0, "h1": 1.0}
    n_components: int  # landscape PCs used by the model / incremental analyses
    n_permutations: int
    n_bootstrap: int
    n_bootstrap_models: int
    alpha: float
    classification: ClassificationCfg
    seed: int

    @property
    def ordinal(self) -> bool:
        return self.outcome_scheme == "ordinal_1_5"


def frozen_path(directory: Path, scale: str, variant: str) -> Path:
    return directory / f"frozen_{scale}{'_' + variant if variant else ''}"


def get_frozen(
    data: StatsData, settings: AnalysisSettings, scale: str, variant: str, directory: Path, fit: bool
) -> FrozenFeatures:
    """Discovery (`fit=True`): fit block scales + projector on these patients and save them.
    Confirmation (`fit=False`): load what discovery froze; never refit."""
    path = frozen_path(directory, scale, variant)
    if not fit:
        return FrozenFeatures.load(path)
    blocks = data.blocks("landscape", scale, variant)
    scales = fit_block_scales(blocks)
    x = combine_blocks(blocks, scales, settings.weights)
    frozen = FrozenFeatures(scales, dict(settings.weights), fit_projector(x, settings.n_components))
    frozen.save(path)
    return frozen


def _design(data: StatsData, quadratic: bool = False) -> pd.DataFrame:
    """Covariates + z-scored benchmarks (the 'classical' side of every comparison).

    ``quadratic=True`` also adds the squared benchmarks. Topology depends on spread and dimension
    non-linearly, so a purely linear adjustment leaves a residual association with the outcome
    (simulation: 6 of 8 adjusted curve tests were falsely significant when topology merely tracked
    dimension; with squares 1 of 8 was). Used for the adjusted curve tests only.
    """
    b = data.benchmarks.reset_index(drop=True)
    sd = b.std(ddof=1).replace(0.0, np.nan)
    z = ((b - b.mean()) / sd).dropna(axis=1, how="all")
    parts = [data.covariates.reset_index(drop=True), z]
    if quadratic:
        parts.append((z**2).add_suffix("_sq"))
    return pd.concat(parts, axis=1)


def _residualize(x: np.ndarray, design: pd.DataFrame) -> np.ndarray:
    d = np.column_stack([np.ones(len(design)), design.to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(d, x, rcond=None)
    return x - d @ beta


def group_curve_analysis(
    data: StatsData, settings: AnalysisSettings, rng: np.random.Generator, scale: str = "norm", variant: str = ""
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(summary for JSON, arrays for figures). For landscapes and Betti curves of H0 and H1:
    group means with bootstrap bands, the trend-with-CPC test, the 1-2 vs 3-5 contrast and the
    same two tests after removing what covariates + benchmarks explain (partial association)."""
    masks = group_labels(data.cpc, GROUPS)
    design = _design(data, quadratic=True)
    y_trend = data.cpc.astype(float)
    y_contrast = (data.cpc >= 3).astype(float)
    summary: dict[str, Any] = {}
    arrays: dict[str, Any] = {"grid": data.grid, "groups": list(GROUPS)}
    for kind in ("landscape", "betti"):
        for h in (0, 1):
            key = curve_key(kind, h, scale, variant)
            if key not in data.curves:
                continue
            curve = data.curves[key]
            bands = bootstrap_bands(curve, masks, settings.n_bootstrap, settings.alpha, rng)
            flat = curve.reshape(curve.shape[0], -1)
            res_curve = _residualize(flat, design).reshape(curve.shape)
            tests = {}
            for tname, y in (("trend_cpc", y_trend), ("contrast_1-2_vs_3-5", y_contrast)):
                raw = curve_association_test(
                    curve, y, data.strata, settings.n_permutations, settings.alpha, rng, data.grid
                )
                y_res = _residualize(y[:, None], design)[:, 0]  # partial association (FWL)
                adj = curve_association_test(
                    res_curve, y_res, data.strata, settings.n_permutations, settings.alpha, rng, data.grid
                )
                tests[tname] = {"raw": raw, "adjusted_for_benchmarks": adj}
            summary[key] = {}
            for tname, pair in tests.items():
                for label, t in (("", pair["raw"]), ("_adjusted", pair["adjusted_for_benchmarks"])):
                    summary[key][tname + label] = {
                        "p_global": t["p_global"],
                        "t_crit": t["t_crit"],
                        "intervals": t["intervals"],
                    }
            arrays[key] = {"bands": bands, "tests": tests}
    return summary, arrays


def scheme_outcome(data: StatsData, scheme: str) -> tuple[np.ndarray, np.ndarray]:
    coded = encode_outcome(pd.Series(data.cpc), scheme)
    mask = coded.notna().to_numpy()
    return coded.to_numpy(dtype=float, na_value=np.nan)[mask].astype(int), mask


def run_analysis(
    data: StatsData,
    settings: AnalysisSettings,
    frozen: FrozenFeatures,
    scale: str = "norm",
    variant: str = "",
    full: bool = True,
    n_jobs: int = 1,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the locked analysis on `data` with frozen features. ``full=False`` skips the group
    curve analysis and the classification benchmark (used by sensitivity analyses).
    Returns (JSON-able results, arrays for figures)."""
    rng = np.random.default_rng(settings.seed)
    y, mask = scheme_outcome(data, settings.outcome_scheme)
    d = data.select(mask)
    results: dict[str, Any] = {
        "outcome_scheme": settings.outcome_scheme,
        "n_patients": int(d.n),
        "cpc_counts": {int(k): int(v) for k, v in zip_strict(*np.unique(d.cpc, return_counts=True))},
        "variant": variant or "primary",
        "scale": scale,
    }
    arrays: dict[str, Any] = {}
    blocks = d.blocks("landscape", scale, variant)

    primary = joint_landscape_test(
        blocks, y, d.strata, settings.n_permutations, rng, frozen.scales, frozen.weights
    )
    results["primary"] = primary

    x = combine_blocks(blocks, frozen.scales, frozen.weights)
    pcs = frozen.projector.transform(x)
    pc_df = pd.DataFrame(pcs, columns=[f"PC{i + 1}" for i in range(pcs.shape[1])])
    results["ordinal_model"] = ordinal_landscape_model(
        blocks, y, d.covariates, frozen.projector, frozen.scales, frozen.weights, settings.ordinal, settings.alpha
    )
    inc = incremental_value(
        d.benchmarks, pc_df, y, d.covariates, settings.ordinal,
        settings.n_bootstrap_models if full else 0, settings.alpha, rng, n_jobs,
    )  # fmt: skip
    results["incremental_value"] = inc

    family = {"joint_landscape": primary["joint"]["p_trend"]}
    if "lr_test" in inc:
        family["incremental_value"] = inc["lr_test"]["p"]
    results["holm_primary_family"] = holm(family)

    if full:
        summary, arrays = group_curve_analysis(d, settings, rng, scale, variant)
        results["group_curves"] = summary
        bin_y, bin_mask = scheme_outcome(d, BINARY_FOR_CLASSIFICATION)
        db = d.select(bin_mask)
        topo = combine_blocks(db.blocks("landscape", scale, variant), frozen.scales, frozen.weights)
        bench = pd.concat([db.covariates.reset_index(drop=True), db.benchmarks.reset_index(drop=True)], axis=1)
        blocks_clf = clf.FeatureBlocks(bench.to_numpy(dtype=float), topo)
        results["classification"] = clf.run_classification(
            blocks_clf, bin_y, db.cpc, db.strata, db.layout, settings.classification,
            settings.n_bootstrap, settings.alpha, settings.seed, n_jobs,
        )  # fmt: skip
        results["classification"]["outcome_scheme"] = BINARY_FOR_CLASSIFICATION
    return results, arrays
