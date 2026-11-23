"""Quantities fitted once on DISCOVERY data and then frozen for confirmation.

Block scales (so H0 and H1 landscapes contribute comparably) and the landscape PCA projector are
properties of the discovery sample. Re-fitting them on confirmation data would let the confirmation
sample shape its own test, so `run_confirmation` only loads them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def block_scale(block: np.ndarray) -> float:
    """sqrt(total variance) of a feature block; dividing by it gives the block unit total variance."""
    block = np.asarray(block, dtype=float)
    total = float(np.sum(np.var(block, axis=0, ddof=1)))
    if not total > 0:
        raise ValueError("Feature block has zero variance; cannot scale it")
    return float(np.sqrt(total))


def fit_block_scales(blocks: dict[str, np.ndarray]) -> dict[str, float]:
    return {name: block_scale(b) for name, b in blocks.items()}


def combine_blocks(
    blocks: dict[str, np.ndarray], scales: dict[str, float], weights: dict[str, float]
) -> np.ndarray:
    """Concatenate blocks as weight_b * block_b / scale_b.

    After scaling every block has unit total variance in the discovery sample, so `weights`
    (the locked `h0_h1_weighting`) are interpretable as relative contributions of H0 and H1 to the
    joint statistic. Weights are on the variance scale: a weight of 2 doubles a block's share of
    the squared distance.
    """
    missing = set(blocks) - set(weights)
    if missing:
        raise KeyError(f"No weight for block(s) {sorted(missing)}")
    parts = [np.sqrt(weights[n]) * np.asarray(b, dtype=float) / scales[n] for n, b in blocks.items()]
    return np.concatenate(parts, axis=1)


@dataclass(frozen=True)
class Projector:
    """Linear PCA projector (centre, then project on the leading right singular vectors)."""

    mean: np.ndarray
    components: np.ndarray  # (k, F)
    explained_variance: np.ndarray  # (k,)

    @property
    def n_components(self) -> int:
        return self.components.shape[0]

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=float) - self.mean) @ self.components.T


def fit_projector(x: np.ndarray, n_components: int) -> Projector:
    x = np.asarray(x, dtype=float)
    k = min(n_components, x.shape[0] - 1, x.shape[1])
    if k < 1:
        raise ValueError("Not enough patients/features for a projector")
    mean = x.mean(axis=0)
    _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    ev = s[:k] ** 2 / (x.shape[0] - 1)
    return Projector(mean=mean, components=vt[:k], explained_variance=ev)


@dataclass(frozen=True)
class FrozenFeatures:
    scales: dict[str, float]
    weights: dict[str, float]
    projector: Projector

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path.with_suffix(".npz"),
            mean=self.projector.mean,
            components=self.projector.components,
            explained_variance=self.projector.explained_variance,
        )
        path.with_suffix(".json").write_text(
            json.dumps({"scales": self.scales, "weights": self.weights}, indent=2)
        )

    @classmethod
    def load(cls, path: Path) -> FrozenFeatures:
        meta_path, npz_path = path.with_suffix(".json"), path.with_suffix(".npz")
        if not (meta_path.exists() and npz_path.exists()):
            raise FileNotFoundError(
                f"No frozen discovery features at {path}; run discovery before confirmation."
            )
        meta = json.loads(meta_path.read_text())
        with np.load(npz_path) as npz:
            proj = Projector(npz["mean"], npz["components"], npz["explained_variance"])
        return cls(scales=meta["scales"], weights=meta["weights"], projector=proj)
