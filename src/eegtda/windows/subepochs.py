"""Sub-epochs: the 2 s pieces (50 % overlap) the coupling estimate uses, each checked for artifacts.

Every piece is checked with windows/artifacts.py on the re-referenced signal, plus the Stage 1 checks
(flat channels, mains) of the 5 s bins it touches. A minute is usable if at least
K = floor(min_clean_fraction x n) of its n pieces are clean (50 of 59).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from eegtda.config import ArtifactCfg, Config
from eegtda.windows.artifacts import detect_artifacts


@dataclass(frozen=True)
class SubEpochPlan:
    n_seg: int  # samples per sub-epoch
    starts: np.ndarray  # sub-epoch starts, in samples from the window start
    k: int  # clean sub-epochs required (and used by Stage 3)

    @property
    def n_max(self) -> int:
        return int(self.starts.size)


def required_clean(n_max: int, fraction: float) -> int:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("min_clean_fraction must be in (0, 1]")
    k = int(np.floor(fraction * n_max + 1e-9))
    if k < 2:
        raise ValueError(f"{n_max} sub-epoch(s) per window leave K={k}; at least 2 are needed")
    return k


def segment_starts(n_samples: int, n_seg: int, overlap: float) -> np.ndarray:
    return np.arange(0, n_samples - n_seg + 1, max(1, int(round(n_seg * (1.0 - overlap)))))


def subepoch_plan(cfg: Config, window_samples: int, sfreq: float) -> SubEpochPlan:
    w = cfg.windows
    n_seg = int(round(w.sub_epoch_s * sfreq))
    starts = segment_starts(window_samples, n_seg, w.overlap)
    return SubEpochPlan(n_seg, starts, required_clean(starts.size, w.min_clean_fraction))


def _qc_span(
    qc: dict[str, np.ndarray] | None, start_s: float, stop_s: float
) -> tuple[float, float, float]:
    """(largest flat-channel share, mean mains share, mean mains uV) over the Stage 1 QC bins touching a span."""
    if qc is None:
        return 0.0, float("nan"), float("nan")
    bin_s = float(qc["bin_s"])
    b0, b1 = int(start_s // bin_s), max(int(np.ceil(stop_s / bin_s)), int(start_s // bin_s) + 1)
    flat = qc["flat_fraction"][b0:b1]
    flat_max = float(np.nanmax(flat)) if flat.size and np.isfinite(flat).any() else 0.0
    mean = lambda v: float(np.nanmean(v)) if v.size and np.isfinite(v).any() else float("nan")  # noqa: E731
    return flat_max, mean(qc["mains_ratio"][b0:b1]), mean(qc["mains_uv"][b0:b1])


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
        flat, mains, mains_uv = _qc_span(qc, t0, t0 + plan.n_seg / sfreq)
        f = detect_artifacts(seg, sfreq, artifact_cfg, flat_fraction=flat, mains_ratio=mains, mains_uv=mains_uv)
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
