"""Sub-epoch quality control (pipeline v2).

Each window is cut, per band, into the sub-epochs the dwPLI estimator uses (decision
`sub_epoch_design`, per band: proposed 2 s / 50 % for theta-alpha, 4 s / 50 % for delta). Every
sub-epoch is checked with the artifact rules (windows/artifacts.py) on the re-referenced signal,
plus the Stage 1 native-rate QC (flat channels, mains share) of the 5 s bins it touches.

A window is usable for a band if at least K sub-epochs are clean, with
    K = floor(clean_subepoch_fraction x n_max)
and n_max the number of sub-epochs that fit in the window (decision `clean_subepoch_fraction`,
proposed 0.85: 59 -> 50 for 2 s / 50 % in 60 s, 29 -> 24 for 4 s / 50 % in 60 s or 2 s / 50 % in
30 s). Stage 3 then uses EXACTLY K clean sub-epochs, so every window of a scale and band has the
same estimation noise. Artifacts are never interpolated.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from eegtda.config import ArtifactCfg, Config
from eegtda.connectivity.dwpli import SubEpochDesign, design_for, segment_starts
from eegtda.windows.artifacts import detect_artifacts


@dataclass(frozen=True)
class SubEpochPlan:
    band: str
    design: SubEpochDesign
    n_seg: int  # samples per sub-epoch
    starts: np.ndarray  # sub-epoch starts, in samples from the window start
    k: int  # clean sub-epochs required (and used by Stage 3)

    @property
    def n_max(self) -> int:
        return int(self.starts.size)


def required_clean(n_max: int, fraction: float) -> int:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("clean_subepoch_fraction must be in (0, 1]")
    k = int(np.floor(fraction * n_max + 1e-9))
    if k < 2:
        raise ValueError(f"{n_max} sub-epoch(s) per window leave K={k}; dwPLI needs at least 2")
    return k


def subepoch_plan(cfg: Config, band: str, window_samples: int, sfreq: float) -> SubEpochPlan:
    design = design_for(cfg, band)
    n_seg = int(round(design.sub_epoch_s * sfreq))
    if n_seg > window_samples:
        raise ValueError(f"{band}: sub-epoch of {design.sub_epoch_s} s is longer than the window")
    starts = segment_starts(window_samples, n_seg, design.overlap)
    k = required_clean(starts.size, float(cfg.decisions.get("clean_subepoch_fraction")))
    return SubEpochPlan(band, design, n_seg, starts, k)


def _qc_span(
    qc: dict[str, np.ndarray] | None, start_s: float, stop_s: float
) -> tuple[float, float]:
    """(largest flat-channel share, mean mains share) over the Stage 1 QC bins touching a span."""
    if qc is None:
        return 0.0, float("nan")
    bin_s = float(qc["bin_s"])
    b0, b1 = int(start_s // bin_s), max(int(np.ceil(stop_s / bin_s)), int(start_s // bin_s) + 1)
    flat, mains = qc["flat_fraction"][b0:b1], qc["mains_ratio"][b0:b1]
    flat_max = float(np.nanmax(flat)) if flat.size and np.isfinite(flat).any() else 0.0
    mains_mean = (
        float(np.nanmean(mains)) if mains.size and np.isfinite(mains).any() else float("nan")
    )
    return flat_max, mains_mean


def clean_subepochs(
    window: np.ndarray,
    sfreq: float,
    plan: SubEpochPlan,
    artifact_cfg: ArtifactCfg,
    qc: dict[str, np.ndarray] | None = None,
    window_start_s: float = 0.0,
) -> tuple[np.ndarray, Counter[str]]:
    """(clean mask over the plan's sub-epochs, count of sub-epochs raising each flag)."""
    clean = np.zeros(plan.n_max, dtype=bool)
    flags: Counter[str] = Counter()
    for i, s in enumerate(plan.starts):
        seg = window[:, s : s + plan.n_seg]
        t0 = window_start_s + s / sfreq
        flat, mains = _qc_span(qc, t0, t0 + plan.n_seg / sfreq)
        f = detect_artifacts(seg, sfreq, artifact_cfg, flat_fraction=flat, mains_ratio=mains)
        clean[i] = not f
        flags.update(f)
    return clean, flags


def mask_to_str(mask: np.ndarray) -> str:
    """'1' = clean, '0' = flagged, in sub-epoch order (compact and readable in the window table)."""
    return "".join("1" if m else "0" for m in np.asarray(mask, dtype=bool))


def str_to_mask(text: str) -> np.ndarray:
    if set(text) - {"0", "1"}:
        raise ValueError("mask string must contain only 0 and 1")
    return np.array([c == "1" for c in text], dtype=bool)
