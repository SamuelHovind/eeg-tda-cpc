"""Controls and sensitivity analyses (each re-runs the primary analysis with ONE thing changed).

Sensitivities that need an upstream recomputation (continuous-background clouds, occupancy
equalisation, Gaussian-null excess, alternative window length / band) read the matching curve
variant from the Stage 4 files (`landscape_h0_norm_cont`, ...). If a variant was not computed the
sensitivity is reported as unavailable with the reason, never silently skipped.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from eegtda.stats.analysis import AnalysisSettings, get_frozen, run_analysis
from eegtda.stats.inputs import StatsData

# name -> what changes. variant = suffix of the curve keys; scale = norm|raw; scheme = outcome coding.
SENSITIVITIES: dict[str, dict[str, str]] = {
    "continuous_background_only": {"variant": "cont"},  # control: windows from continuous background only
    "occupancy_equalized": {"variant": "occ"},  # 'which states' vs 'how long'
    "raw_scale_landscapes": {"scale": "raw"},  # no scale normalization
    "cpc_1_2_vs_4_5": {"scheme": "1-2_vs_4-5"},  # labelled sensitivity outcome contrast
    "exclude_non_neurological_cpc5": {"needs": "non_neurological_cpc5"},
    "gaussian_null": {"variant": "excess"},  # sensitivity only, never a validity claim
    "alternative_window_length": {"variant": "altwin"},
    "alternative_band": {"variant": "altband"},
}


def _brief(res: dict[str, Any]) -> dict[str, Any]:
    p = res["primary"]
    inc = res["incremental_value"]
    return {
        "available": True,
        "n_patients": res["n_patients"],
        "outcome_scheme": res["outcome_scheme"],
        "joint": {"r2": p["joint"]["r2_trend"], "p": p["joint"]["p_trend"]},
        "h0": {"r2": p["h0"]["r2_trend"], "p": p["h0"]["p_trend"]},
        "h1": {"r2": p["h1"]["r2_trend"], "p": p["h1"]["p_trend"]},
        "incremental_lr_p": inc.get("lr_test", {}).get("p"),
        "partial_pseudo_r2": inc.get("partial_pseudo_r2"),
    }


def run_sensitivities(
    data: StatsData,
    settings: AnalysisSettings,
    directory: Path,
    fit: bool,
    which: tuple[str, ...] = tuple(SENSITIVITIES),
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Primary joint test + incremental value for each sensitivity (no classification, no
    bootstrap). ``fit=True`` (discovery) fits and saves the frozen features of each variant;
    ``fit=False`` (confirmation) loads them."""
    out: dict[str, Any] = {}
    for name in which:
        spec = SENSITIVITIES[name]
        if "needs" in spec:
            mask = data.meta.get(spec["needs"])
            if mask is None:
                out[name] = {
                    "available": False,
                    "reason": f"{spec['needs']} is not derivable from the metadata (no cause_of_death column)",
                }
                continue
            sub, st = data.select(~mask), settings
            scale, variant = "norm", ""
        else:
            sub = data
            st = replace(settings, outcome_scheme=spec["scheme"]) if "scheme" in spec else settings
            scale, variant = spec.get("scale", "norm"), spec.get("variant", "")
        if not sub.has_variant("landscape", scale, variant):
            out[name] = {"available": False, "reason": f"curve variant ({scale}, {variant or 'primary'}) not computed"}
            continue
        # variants that reuse the primary curves also reuse the primary frozen features
        reuse_primary = (scale, variant) == ("norm", "")
        frozen = get_frozen(sub, st, scale, variant, directory, fit and not reuse_primary)
        res, _ = run_analysis(sub, st, frozen, scale, variant, full=False, n_jobs=n_jobs)
        out[name] = _brief(res)
    return out
