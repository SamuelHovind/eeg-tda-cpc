"""Stage 0 deliverables: flow diagram counts and CPC distribution tables.

The flow table (results/cohort_flow.csv) is for export from the secure side: CPC grouped
1-2 / 3 / 4-5 / missing, cells 1-4 masked. Rerun Stage 0 after Stage 4 to add the window-count step.
"""

from __future__ import annotations

import pandas as pd

from eegtda.cohort.metadata import index_recordings, load_outcomes, load_patients
from eegtda.config import Config
from eegtda.paths import Paths

CPC_GROUPS: tuple[str, ...] = ("1-2", "3", "4-5", "missing")
MIN_CELL = 5  # cells 1-4 are printed as "<5" (secure-side export rule)


def cpc_group(cpc: float) -> str:
    if pd.isna(cpc):
        return "missing"
    return "1-2" if cpc <= 2 else "3" if cpc == 3 else "4-5"


def mask_row(counts: dict[str, int], hide: frozenset[str] = frozenset()) -> dict[str, str]:
    """Cells 1-4 show "<5", those in `hide` "*". If the row total would give the hidden cells away (only
    one is hidden, or they can only be all 1 or all 4), the smallest visible cell is hidden too."""
    out = {k: "<5" if 0 < v < MIN_CELL else "*" if k in hide else str(v) for k, v in counts.items()}
    hidden = [counts[k] for k, x in out.items() if x in ("<5", "*")]
    if len(hidden) == 1 or (hidden and sum(hidden) in (len(hidden), 4 * len(hidden))):
        visible = sorted((v, k) for k, v in counts.items() if out[k] == str(v) and v > 0)
        if visible:
            out[visible[0][1]] = "*"
    return out


def mask_steps(rows: list[dict[str, int]]) -> list[dict[str, str]]:
    """Rows of a flow, each a part of the one before. A cell that differs by 1-4 from the next cell shown
    is hidden, because the difference would be a small count; the last row is kept."""
    out: list[dict[str, str]] = []
    shown = dict(rows[-1])
    for r in reversed(rows):
        hide = frozenset(k for k, v in r.items() if 0 < v - shown[k] < MIN_CELL)
        out.append(mask_row(r, hide))
        shown.update({k: v for k, v in r.items() if out[-1][k] == str(v)})
    return out[::-1]


def flow_counts(cfg: Config) -> pd.DataFrame:
    """Unmasked counts by CPC group at each inclusion step (patients and recordings).

    Steps: everyone in metadata.csv -> a recording on the analysis days -> a 19-channel recording
    there (= eligible) -> enough usable windows for Stage 4 (once Stage 4 has run). Recording rows show what the day, layout and duplicate rules removed.
    Outcome-linked; counts only.
    """
    paths = Paths.from_config(cfg)
    outcomes = load_outcomes(cfg)
    group = outcomes.set_index("patient_id")["cpc"].map(cpc_group)
    patients = load_patients(cfg).set_index("patient_id")
    rec = index_recordings(cfg)
    rec = rec.assign(group=rec["patient_id"].map(group).fillna("missing"))
    days = "/".join(str(d) for d in cfg.cohort.analysis_days)

    on_days = set(rec.loc[rec["in_analysis_days"], "patient_id"])
    eligible = set(patients.index[patients["eligible"].astype(bool)])
    steps: list[tuple[str, str, pd.Series]] = [
        ("patients", "in metadata.csv", group),
        ("patients", f"with a recording on day {days}", group[group.index.isin(list(on_days))]),
        (
            "patients",
            f"with a 19-channel recording on day {days} (eligible)",
            group[group.index.isin(list(eligible))],
        ),
    ]
    topo = [pid for pid in eligible if paths.topology(pid).exists()]
    if topo:
        steps.append(
            ("patients", "with enough usable windows (Stage 4)", group[group.index.isin(topo)])
        )
    r_on = rec[rec["in_analysis_days"]]
    r_full = r_on[r_on["eeg_complete"].astype(bool)]
    steps += [
        ("recordings", "in metadata.csv", rec["group"]),
        ("recordings", f"on day {days}", r_on["group"]),
        ("recordings", f"on day {days} with all 19 channels", r_full["group"]),
        ("recordings", "duplicate copies removed", rec.loc[rec["duplicate_of"] != "", "group"]),
        (
            "recordings",
            "possible duplicates kept (no header start time)",
            rec.loc[rec["possible_duplicate"], "group"],
        ),
        ("recordings", "analysed", rec.loc[rec["analysed"], "group"]),
    ]
    rows = []
    for unit, step, s in steps:
        vc = s.value_counts()
        row = {"unit": unit, "step": step, **{g: int(vc.get(g, 0)) for g in CPC_GROUPS}}
        row["total"] = int(len(s))
        rows.append(row)
    return pd.DataFrame(rows, columns=["unit", "step", *CPC_GROUPS, "total"])


def flow_table(cfg: Config) -> pd.DataFrame:
    """Flow counts with small cells masked, written to results/cohort_flow.csv."""
    counts = flow_counts(cfg)
    masked = []
    nested = {"patients": counts["unit"] == "patients",  # each step is a part of the one before
              "recordings": (counts["unit"] == "recordings") & ~counts["step"].str.contains("duplicate")}  # fmt: skip
    other = ~(nested["patients"] | nested["recordings"])
    cells: dict[int, dict[str, str]] = {i: mask_row({g: int(counts.at[i, g]) for g in CPC_GROUPS}) for i in counts.index[other]}
    for m in nested.values():
        rows = [{g: int(counts.at[i, g]) for g in CPC_GROUPS} for i in counts.index[m]]
        cells.update(zip(counts.index[m], mask_steps(rows)))
    for i in counts.index:
        whole = all(v not in ("<5", "*") for v in cells[i].values())  # a total beside a hidden cell helps to find it
        masked.append({"unit": counts.at[i, "unit"], "step": counts.at[i, "step"], **cells[i],
                       "total": str(counts.at[i, "total"]) if whole else "-"})  # fmt: skip
    table = pd.DataFrame(masked, columns=list(counts.columns))
    paths = Paths.from_config(cfg)
    paths.results.mkdir(parents=True, exist_ok=True)
    table.to_csv(paths.results / "cohort_flow.csv", index=False)
    return table
