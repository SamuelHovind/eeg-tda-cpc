"""Outcome coding (pipeline v2). CPC at discharge, 1-5; every scheme is a function of it.

  grouped_3    CPC 1-2 / 3 / 4-5 -> 0 / 1 / 2 (the primary coding; ordered)
  1-2_vs_3-5   0 / 1                (the AUROC contrast: worse than CPC 1-2)
  1-2_vs_4-5   0 / 1, CPC 3 missing (sensitivity; dropping CPC 3 inflates effects)
  1-2_vs_3     0 / 1, CPC 4-5 missing (survivors; sensitivity, runs only with enough CPC 3)

The non-neurological CPC 5 exclusion is not possible: the metadata has no cause of death.
"""

from __future__ import annotations

import pandas as pd

from eegtda.schemas import CPC_CATEGORIES

SCHEMES = ("grouped_3", "1-2_vs_3-5", "1-2_vs_4-5", "1-2_vs_3")
_MAPS = {
    "grouped_3": {1: 0, 2: 0, 3: 1, 4: 2, 5: 2},
    "1-2_vs_3-5": {1: 0, 2: 0, 3: 1, 4: 1, 5: 1},
    "1-2_vs_4-5": {1: 0, 2: 0, 4: 1, 5: 1},
    "1-2_vs_3": {1: 0, 2: 0, 3: 1},
}


def encode_outcome(cpc: pd.Series, scheme: str) -> pd.Series:
    """CPC (1-5) -> analysis outcome (nullable Int64; missing where the scheme excludes a category)."""
    if scheme not in SCHEMES:
        raise ValueError(f"Unknown outcome scheme {scheme!r}; choose from {SCHEMES}")
    bad = set(cpc.dropna().unique()) - set(CPC_CATEGORIES)
    if bad:
        raise ValueError(f"CPC values outside 1-5: {sorted(bad)}")
    return cpc.map(_MAPS[scheme]).astype("Int64")
