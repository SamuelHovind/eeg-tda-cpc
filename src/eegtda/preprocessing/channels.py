"""Channel naming, selection and units.

The dataset uses old 10-20 names (T3/T4/T5/T6) and carries non-EEG channels (EKG, EMG1-3, A1/A2,
MK). Only the 19 scalp channels in schemas.CHANNELS_1020 enter the connectivity vectors.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

from eegtda.schemas import CHANNELS_1020

_UNIT_TO_UV = {
    "uv": 1.0,
    "µv": 1.0,  # micro sign
    "μv": 1.0,  # greek mu
    "âμv": 1.0,  # UTF-8 micro sign read as latin-1 ("Âµv", casefolded)
    "microvolt": 1.0,
    "microvolts": 1.0,
    "mv": 1e3,
    "millivolt": 1e3,
    "v": 1e6,
    "volt": 1e6,
}


def _key(label: str) -> str:
    """Case-insensitive label key; a trailing "-Ref" ('Fp1-Ref', seen in a few EDFs) is dropped."""
    k = label.strip().casefold()
    return k[:-4] if k.endswith("-ref") else k


def map_channel_names(raw_names: Iterable[str], aliases: Mapping[str, str]) -> dict[str, str]:
    """raw label -> canonical 10-20 name, for scalp channels only.

    A label maps if it equals a canonical name or an alias (case-insensitive), e.g. T3 -> T7.
    Anything else (EKG, EMG*, A1/A2, MK, unknown) is left out; see `unmapped`. Raises if two raw
    labels would map to the same canonical channel (e.g. both 'T3' and 'T7' present).
    """
    canonical = {_key(c): c for c in CHANNELS_1020}
    alias = {_key(k): v for k, v in aliases.items()}
    mapping: dict[str, str] = {}
    for raw in raw_names:
        k = _key(raw)
        target = alias.get(k) or canonical.get(k)
        if target is not None and target in CHANNELS_1020:
            if raw in mapping:
                raise ValueError(f"label {raw!r} occurs twice")
            mapping[raw] = target
    seen: dict[str, str] = {}
    for raw, target in mapping.items():
        if target in seen:
            raise ValueError(f"Labels {seen[target]!r} and {raw!r} both map to {target}")
        seen[target] = raw
    return mapping


def missing_channels(mapping: Mapping[str, str]) -> list[str]:
    """Canonical scalp channels not covered by the mapping."""
    return [c for c in CHANNELS_1020 if c not in set(mapping.values())]


def unmapped(raw_names: Iterable[str], mapping: Mapping[str, str], non_eeg_labels: Iterable[str]) -> list[str]:
    """Labels that are neither mapped scalp channels nor known non-EEG channels (worth a look)."""
    known_non_eeg = {_key(x) for x in non_eeg_labels}
    return [r for r in raw_names if r not in mapping and _key(r) not in known_non_eeg]


def unit_scale_to_uv(dimension: str) -> float:
    """Multiplier converting a physical dimension string to microvolts; NaN if unrecognised."""
    return _UNIT_TO_UV.get(_key(dimension), math.nan)
