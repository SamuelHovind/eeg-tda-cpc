"""Flow table: patients and recordings per CPC group at each step.

The flow table is for export from the secure side: CPC grouped 1-2 / 3 / 4-5 / missing, cells 1-4 masked.
It is made at the end of part 1 (study.py) and is the only place where losses per CPC group are shown.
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


def shares(counts: dict[str, int], step: int) -> dict[str, str]:
    """The parts of one whole in per cent, rounded to `step`. Hidden as in mask_row; the rounding keeps the
    counts of all patients minus those of the CPC groups from giving a hidden one away."""
    total, out = sum(counts.values()), {}
    for k, v in mask_row(counts).items():
        x = step * round(100 * counts[k] / total / step) if total else 0
        out[k] = v if v in ("<5", "*") else f"under {step} %" if v != "0" and x < step else f"{x} %"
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


def hide_groups(n: dict[str, int], everyone: dict[str, int], unknown: int) -> dict[str, int | str]:
    """Sizes of the CPC groups as they may be reported. everyone: the same groups for all analysed patients;
    unknown: analysed patients without a CPC. Hidden as in the flow table, and also where the difference
    to that table would be a small count."""
    cells = mask_row({**{g: int(v) for g, v in everyone.items()}, "missing": int(unknown)})
    out: dict[str, int | str] = {}
    for g, v in n.items():
        gone = int(everyone[g]) - int(v)
        out[g] = cells[g] if cells[g] in ("<5", "*") else f"up to {everyone[g]}" if 0 < gone < MIN_CELL else int(v)
    return out


def flow_counts(cfg: Config, later: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Unmasked counts by CPC group at each inclusion step (patients and recordings). `later`: name and
    patients of the steps after Stage 0. Outcome-linked; counts only."""
    outcomes = load_outcomes(cfg)
    group = outcomes.set_index("patient_id")["cpc"].map(cpc_group)
    patients = load_patients(cfg).set_index("patient_id")
    rec = index_recordings(cfg)
    rec = rec.assign(group=rec["patient_id"].map(group).fillna("missing"))
    days = "/".join(str(d) for d in cfg.cohort.analysis_days)
    on_days = rec.loc[rec["in_analysis_days"], "patient_id"].unique().tolist()
    eligible = patients.index[patients["eligible"].astype(bool)].tolist()
    who = {"in metadata.csv": list(group.index), f"with a recording on day {days}": on_days,
           f"with a 19-channel recording on day {days} (eligible)": eligible, **(later or {})}  # fmt: skip
    steps = [("patients", k, group[group.index.isin(v)]) for k, v in who.items()]
    r_on = rec[rec["in_analysis_days"]]
    r_full = r_on[r_on["eeg_complete"].astype(bool)]
    steps += [
        ("recordings", "in metadata.csv", rec["group"]),
        ("recordings", f"on day {days}", r_on["group"]),
        ("recordings", f"on day {days} with all 19 channels", r_full["group"]),
        ("recordings", "duplicate copies removed", rec.loc[rec["duplicate_of"] != "", "group"]),
        ("recordings", "possible duplicates kept (no header start time)", rec.loc[rec["possible_duplicate"], "group"]),
        ("recordings", "analysed", rec.loc[rec["analysed"], "group"]),
    ]
    rows = []
    for unit, step, s in steps:
        vc = s.value_counts()
        rows.append({"unit": unit, "step": step, **{g: int(vc.get(g, 0)) for g in CPC_GROUPS}, "total": len(s)})
    return pd.DataFrame(rows, columns=["unit", "step", *CPC_GROUPS, "total"])


def flow_table(cfg: Config, later: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Flow counts with small cells masked, written to results/study/cohort_flow.csv. Made once, after the
    last step is known: two versions with different steps could be subtracted from each other."""
    counts = flow_counts(cfg, later)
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
    f = Paths.from_config(cfg).results / "study" / "cohort_flow.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(f, index=False)
    return table
