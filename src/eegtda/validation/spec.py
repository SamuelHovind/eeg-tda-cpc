"""Stage 8 input: the cohort specification, read from the masked pilot export (pipeline v2).

From pilot_report.json (`stage8_inputs`, `reliability`), cohort_groups.json and decide_trace.json:
  key           the candidate Stage 9 will test: the chosen one, else the one named by the
                configuration's decisions (or --key)
  groups        CPC 1-2 / 3 / 4-5 counts of the half the confirmatory test runs on, scaled by the
                pilot's share of non-suppressed patients (the Stage 9 population)
  readout       mean, SD, share of zeros, quantiles (2.5 % ... 97.5 %): the marginal the simulator
                reproduces
  block         names and correlation matrix of the clique counts, bm_ measures and nu_ covariates
  corr_readout  the readout's correlations with the block
  reliability   split-half reliability (Spearman-Brown) of the readout
  block_reliability
                split-half reliability of each block column where it could be measured
  share_min_8 / share_min_16
                for the 8- vs 16-minute comparison
Masked values ("<5", null) are refused where a number is needed, with the field named.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from eegtda.stats.data import GROUP_NAMES


class SpecError(ValueError):
    """The export lacks (or masks) a number the simulation needs."""


def _num(x: Any, what: str) -> float:
    if isinstance(x, bool) or x is None or isinstance(x, str):
        raise SpecError(f"{what} is missing or masked ({x!r}) in the export")
    v = float(x)
    if not math.isfinite(v):
        raise SpecError(f"{what} is not finite in the export")
    return v


@dataclass
class CohortSpec:
    key: str
    groups: dict[str, int]
    readout_mean: float
    readout_sd: float
    share_zero: float
    quantile_levels: np.ndarray
    quantiles: np.ndarray
    block_columns: list[str]
    block_corr: np.ndarray
    corr_readout: np.ndarray
    covariates: list[str]
    reliability: float
    share_min_8: float
    share_min_16: float
    block_reliability: list[float | None] = field(default_factory=list)  # split-half, per column
    adjusters: list[str] = field(default_factory=list)  # Stage 9 M0 spline adjusters in the block
    adjuster_only: list[str] = field(default_factory=list)  # adjusters that are not comparators
    spline_knots: int = 4
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(sum(self.groups.values()))

    @property
    def is_count(self) -> bool:
        return bool(np.allclose(self.quantiles, np.round(self.quantiles)))

    def comparator_columns(self) -> list[str]:
        return [c for c in self.block_columns
                if c not in self.covariates and c not in self.adjuster_only]  # fmt: skip

    def scaled(self, factor: float, reliability: float | None = None) -> CohortSpec:
        """The same cohort with every group scaled by `factor` (e.g. the 16-minute group)."""
        g = {k: max(int(round(v * factor)), 0) for k, v in self.groups.items()}
        return replace(
            self, groups=g, reliability=self.reliability if reliability is None else reliability
        )


def spearman_brown(r: float, k: float) -> float:
    return k * r / (1 + (k - 1) * r)


def load_spec(export_dir: Path, key: str | None = None, subset: str = "confirmation",
              fallback_key: str | None = None) -> CohortSpec:  # fmt: skip
    d = Path(export_dir)
    rep = json.loads((d / "pilot_report.json").read_text(encoding="utf-8"))
    s8 = rep.get("stage8_inputs") or {}
    if not s8.get("available"):
        raise SpecError(
            "pilot_report.json has no stage8_inputs: rerun Stage 7 and the export with this version"
        )
    trace = (
        json.loads((d / "decide_trace.json").read_text(encoding="utf-8"))
        if (d / "decide_trace.json").exists()
        else {}
    )
    key = key or trace.get("chosen") or fallback_key
    if not key:
        raise SpecError(
            "no candidate: the pilot chose none; pass --key or a config whose decisions name one"
        )
    cand = (s8.get("candidates") or {}).get(key)
    if not cand or "quantiles" not in cand or cand.get("quantiles") is None:
        raise SpecError(f"stage8_inputs has no usable summary for {key}")
    block = (s8.get("blocks") or {}).get(cand["block"]) or {}
    corr = np.array([[_num(v, f"block correlation of {cand['block']}") for v in row]
                     for row in block.get("correlation") or []])  # fmt: skip
    if corr.size == 0:
        raise SpecError(f"block {cand['block']} has no correlation matrix")
    gfile = d / "cohort_groups.json"
    if not gfile.exists():
        raise SpecError(
            "cohort_groups.json missing from the export (Stage 0 cohort_cpc_distribution.csv)"
        )
    subsets = json.loads(gfile.read_text(encoding="utf-8")).get("subsets") or {}
    if subset not in subsets:
        raise SpecError(f"cohort_groups.json has no {subset} counts")
    share = _num(s8.get("share_non_suppressed"), "share_non_suppressed")
    groups = {
        g: int(round(_num(subsets[subset].get(g), f"{subset} {g} count") * share))
        for g in GROUP_NAMES
    }
    rel = (rep.get("reliability") or {}).get("candidates", {}).get(key, {}).get("reliability")
    return CohortSpec(
        key=key, groups=groups,
        readout_mean=_num(cand.get("mean"), "readout mean"), readout_sd=_num(cand.get("sd"), "readout SD"),
        share_zero=_num(cand.get("share_zero"), "share of zeros"),
        quantile_levels=np.array(s8["quantile_levels"], dtype=float),
        quantiles=np.array([_num(q, "readout quantile") for q in cand["quantiles"]]),
        block_columns=list(block["columns"]), block_corr=corr,
        corr_readout=np.array([_num(v, "readout correlation") for v in cand["corr_with_block"]]),
        covariates=list(s8.get("covariates") or []),
        reliability=min(max(_num(rel, f"reliability of {key}"), 0.0), 0.99),
        share_min_8=_num(s8.get("share_min_8"), "share_min_8"),
        share_min_16=_num(s8.get("share_min_16"), "share_min_16"),
        block_reliability=[None if (v is None or isinstance(v, str)) else float(v)
                           for v in (block.get("reliability") or [None] * len(block["columns"]))],
        adjusters=[c for c in (s8.get("adjusters") or []) if c in block["columns"]],
        adjuster_only=[c for c in (s8.get("adjuster_only") or []) if c in block["columns"]],
        spline_knots=int(s8.get("spline_knots") or 4),
        meta={"subset": subset, "share_non_suppressed": share, "n_pilot": s8.get("n_pilot"),
              "verdict": trace.get("verdict")},
    )  # fmt: skip
