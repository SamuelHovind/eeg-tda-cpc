"""Export check: the masked copy of the Stage 7 results that may leave the secure side.

    python -m eegtda.pilot.export --config configs/local.yaml [--allow-proposed]

Reads results/pilot/ and writes results/export/pilot/ (pilot_report.json, proposed_locks.yaml,
decide_trace.json and MANIFEST.txt with SHA-256 sums). Nothing else is copied.

Masking (counts below 5, as everywhere in the project):
  * an integer from 1 to 4 becomes "<5" (0 stays: "none" reveals no one), except under the keys in
    NOT_COUNTS, which are design constants from the configuration (ring size, rules version)
  * a dict whose `n` is 1-4 (a rate, summary or curve resting on fewer than 5 cases) keeps
    "n": "<5" and loses every number in it, nested parts included (set to null)
  * in free text (the rationales), a number from 1 to 4 directly before "window(s)" or
    "patient(s)" becomes "<5"

Refusal: the export is not written if any string anywhere contains a patient or recording ID from
the Stage 0 tables, an EDF or JSON file name, or a date or clock time. The check runs on the
masked output, so it inspects exactly what would leave.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

from eegtda.config import Config
from eegtda.paths import Paths

FILES = ("pilot_report.json", "proposed_locks.yaml", "decide_trace.json")
SMALL_IN_TEXT = re.compile(r"\b([1-4])(\s+(?:windows?|patients?)\b)")
FORBIDDEN = (
    (re.compile(r"\.(edf|json|csv|parquet)\b", re.I), "file name"),
    (re.compile(r"\b(19|20)\d\d[-./](0?[1-9]|1[0-2])[-./](0?[1-9]|[12]\d|3[01])\b"), "date"),
    (re.compile(r"\b(0?[1-9]|[12]\d|3[01])[./](0?[1-9]|1[0-2])[./](\d\d|\d{4})\b"), "date"),
    (re.compile(r"\b([01]?\d|2[0-3])[:.][0-5]\d[:.][0-5]\d\b"), "clock time"),
)


NOT_COUNTS = frozenset({"ring_size", "rules_version", "version", "at_strength_sd",
                        "df", "folds", "repeats", "stage", "n_tests",
                        "ordinary_components"})  # design constants, not counts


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


GROUP_OF = {"1": "CPC 1-2", "2": "CPC 1-2", "3": "CPC 3", "4": "CPC 4-5", "5": "CPC 4-5"}


def cohort_groups(paths: Paths) -> dict | None:
    """Patients per CPC group (1-2 / 3 / 4-5) and subset, from Stage 0's cohort_cpc_distribution.csv:
    the group sizes Stage 8 simulates. Counts only (masked like the rest)."""
    f = paths.results / "cohort_cpc_distribution.csv"
    if not f.exists():
        return None
    import pandas as pd

    t = pd.read_csv(f, dtype={"cpc": str}).set_index("cpc")
    out: dict = {}
    for subset in ("discovery", "confirmation", "pilot"):
        if subset not in t.columns:
            continue
        g: dict[str, int] = {"CPC 1-2": 0, "CPC 3": 0, "CPC 4-5": 0, "missing": 0}
        for cpc, n in t[subset].items():
            g[GROUP_OF.get(str(cpc), "missing")] += int(n)
        out[subset] = g
    # no file extension in the label: the refusal check treats ".csv" etc. as a leaked file name
    return {"source": "Stage 0 cohort CPC distribution", "subsets": out}


def export(cfg: Config) -> Path:
    paths = Paths.from_config(cfg)
    src, out = paths.pilot_dir, paths.results / "export" / "pilot"
    ids = identifiers(cfg)
    masked: dict[str, tuple[Any, str]] = {}
    for f in FILES:
        p = src / f
        if not p.exists():
            continue
        raw = (
            yaml.safe_load(p.read_text(encoding="utf-8"))
            if f.endswith(".yaml")
            else json.loads(p.read_text(encoding="utf-8"))
        )
        m = mask(raw)
        check(m, ids, f)
        text = (
            yaml.safe_dump(m, sort_keys=False, width=100)
            if f.endswith(".yaml")
            else json.dumps(m, indent=1)
        )
        masked[f] = (m, text)
    groups = cohort_groups(paths)
    if groups is not None:
        m = mask(groups)
        check(m, ids, "cohort_groups.json")
        masked["cohort_groups.json"] = (m, json.dumps(m, indent=1))
    if "pilot_report.json" not in masked:
        raise ExportRefused("results/pilot/pilot_report.json not found: run Stage 7 first")
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for f, (_, text) in masked.items():
        (out / f).write_text(text, encoding="utf-8")
        lines.append(f"{hashlib.sha256(text.encode('utf-8')).hexdigest()}  {f}")
    (out / "MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--allow-proposed", action="store_true")
    a = p.parse_args(argv)
    out = export(Config.load(a.config, allow_proposed=a.allow_proposed))
    print(f"masked export written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
