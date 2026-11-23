"""Deterministic, key-addressable random generators (reproducible under parallel execution)."""

from __future__ import annotations

import hashlib

import numpy as np


def _key_to_int(key: object) -> int:
    return int(hashlib.sha256(str(key).encode()).hexdigest()[:8], 16)


def make_rng(base_seed: int, *keys: object) -> np.random.Generator:
    """Generator that depends only on (base_seed, keys), e.g. make_rng(seed, patient_id, "subsample", 3)."""
    return np.random.default_rng(np.random.SeedSequence([base_seed, *map(_key_to_int, keys)]))
