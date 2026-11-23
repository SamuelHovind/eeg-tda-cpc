"""Outcome coding. All five CPC categories are always shown; the model uses the locked coding."""

from __future__ import annotations

import pandas as pd

from eegtda.schemas import CPC_CATEGORIES

SCHEMES = ("ordinal_1_5", "1-2_vs_3-5", "1-2_vs_4-5")
SENSITIVITY_SCHEME = "1-2_vs_4-5"  # labelled sensitivity analysis; dropping CPC 3 inflates effects

_BINARY_MAPS = {
    "1-2_vs_3-5": {1: 0, 2: 0, 3: 1, 4: 1, 5: 1},
    "1-2_vs_4-5": {1: 0, 2: 0, 4: 1, 5: 1},  # CPC 3 -> missing
}


def encode_outcome(cpc: pd.Series, scheme: str) -> pd.Series:
    """CPC (1-5) -> analysis outcome (nullable Int64; missing where the scheme excludes a category)."""
    if scheme not in SCHEMES:
        raise ValueError(f"Unknown outcome scheme {scheme!r}; choose from {SCHEMES}")
    bad = set(cpc.dropna().unique()) - set(CPC_CATEGORIES)
    if bad:
        raise ValueError(f"CPC values outside 1-5: {sorted(bad)}")
    out = cpc if scheme == "ordinal_1_5" else cpc.map(_BINARY_MAPS[scheme])
    return out.astype("Int64")


def is_non_neurological_death(cause_of_death: pd.Series) -> pd.Series:
    """Flag CPC 5 deaths from non-neurological causes (cardiac, multi-organ failure, ...).
    Category coding is dataset-specific. Used for the 'exclude non-neurological CPC 5' sensitivity."""
    raise NotImplementedError("Stage 11: dataset-specific coding")
