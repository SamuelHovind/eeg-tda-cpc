"""What may leave the secure side: small counts masked, and nothing that points to a patient.

  * a whole number from 1 to 4 becomes "<5", except under NOT_COUNTS (constants of the design); 0 stays
  * a dict whose `n` is 1-4 loses every number in it
  * counts that would give away a small one by subtraction are hidden where they are made
    (cohort/reporting.mask_row, mask_steps; milestone1.near)
Refused: any text with a patient or recording ID, a file name, a date or a clock time.
"""

from __future__ import annotations

import re
from typing import Any

from eegtda.config import Config
from eegtda.paths import Paths

SMALL_IN_TEXT = re.compile(r"\b([1-4])(\s+patients?\b)")
FORBIDDEN = (
    (re.compile(r"\.(edf|json|csv|parquet)\b", re.I), "file name"),
    (re.compile(r"\b(19|20)\d\d[-./](0?[1-9]|1[0-2])[-./](0?[1-9]|[12]\d|3[01])\b"), "date"),
    (re.compile(r"\b(0?[1-9]|[12]\d|3[01])[./](0?[1-9]|1[0-2])[./](\d\d|\d{4})\b"), "date"),
    (re.compile(r"\b([01]?\d|2[0-3])[:.][0-5]\d[:.][0-5]\d\b"), "clock time"),
)


NOT_COUNTS = frozenset({"grid"})


class ExportRefused(ValueError):
    pass


def _small(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 0 < v < 5


def _numeric(v: Any) -> bool:
    """A number, or a non-empty (nested) list of numbers and nulls (a curve, a CI)."""
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return True
    return isinstance(v, list) and len(v) > 0 and all(u is None or _numeric(u) for u in v)


def _null_numbers(x: Any) -> Any:
    """Every number (and list of numbers) inside x set to null; text and flags kept."""
    if isinstance(x, dict):
        return {k: _null_numbers(v) for k, v in x.items()}
    if _numeric(x):  # a number, or a list of numbers (a curve, a CI)
        return None
    if isinstance(x, list):
        return [_null_numbers(v) for v in x]
    return mask(x)


def mask(x: Any, key: str | None = None) -> Any:
    if isinstance(x, dict):
        if _small(x.get("n")):
            return {k: ("<5" if k == "n" else _null_numbers(v)) for k, v in x.items()}
        return {k: mask(v, k) for k, v in x.items()}
    if isinstance(x, list):
        return [mask(v, key) for v in x]
    if _small(x) and key not in NOT_COUNTS:
        return "<5"
    if isinstance(x, str):
        return SMALL_IN_TEXT.sub(r"<5\2", x)
    return x


def _strings(x: Any):
    if isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)
    elif isinstance(x, str):
        yield x


def _recognisable(v: str) -> bool:
    """Short IDs cannot be told from ordinary text: a patient "350" would match every "n = 350" and
    block the export. The reports hold only counts and fixed words, never values read from a key."""
    return len(v) >= (6 if v.isdigit() else 3)


def identifiers(cfg: Config) -> set[str]:
    """Patient and recording IDs from the Stage 0 tables (empty if they are not there)."""
    import pandas as pd

    paths = Paths.from_config(cfg)
    ids: set[str] = set()
    for table, cols in (
        (paths.patients_table, ("patient_id",)),
        (paths.recordings_table, ("patient_id", "recording_id")),
    ):
        if table.exists():
            t = pd.read_parquet(table)
            for c in cols:
                if c in t:
                    ids |= {str(v) for v in t[c].dropna().unique() if _recognisable(str(v))}
    return ids


def check(obj: Any, ids: set[str], name: str) -> None:
    for s in _strings(obj):
        for pat, what in FORBIDDEN:
            if pat.search(s):
                raise ExportRefused(f"{name}: a {what} appears in the output")
        for i in ids:
            if i in s:
                raise ExportRefused(f"{name}: a patient or recording ID appears in the output")
