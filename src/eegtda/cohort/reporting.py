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


def mask_row(counts: dict[str, int]) -> dict[str, str]:
    """Cells 1-4 show "<5". If exactly one cell of the row is hidden, the smallest visible cell is
    hidden too ("*"), so it cannot be recovered from the row total (as in scripts/coverage_counts.py)."""
    out = {k: ("<5" if 0 < v < MIN_CELL else str(v)) for k, v in counts.items()}
    hidden = [k for k, v in counts.items() if 0 < v < MIN_CELL]
    if len(hidden) == 1:
        visible = sorted((v, k) for k, v in counts.items() if v >= MIN_CELL)
        if visible:
            out[visible[0][1]] = "*"
    return out


def flow_counts(cfg: Config) -> pd.DataFrame:
    """Unmasked counts by CPC group at each inclusion step (patients and recordings).

    Steps: everyone in metadata.csv -> a recording on the analysis days -> a 19-channel recording
    there (= eligible) -> enough usable windows for Stage 4 (only once Stage 4 has run for every
    eligible patient). Recording rows show what the day, layout and duplicate rules removed.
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
    excluded = [
        pid for pid in eligible if paths.topology(pid).with_suffix(".excluded.json").exists()
    ]
    if eligible and len(topo) + len(excluded) == len(eligible):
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
    for r in counts.to_dict("records"):
        cells = mask_row({g: r[g] for g in CPC_GROUPS})
        total = r["total"]
        masked.append({"unit": r["unit"], "step": r["step"], **cells,
                       "total": "<5" if 0 < total < MIN_CELL else str(total)})  # fmt: skip
    table = pd.DataFrame(masked, columns=list(counts.columns))
    paths = Paths.from_config(cfg)
    paths.results.mkdir(parents=True, exist_ok=True)
    table.to_csv(paths.results / "cohort_flow.csv", index=False)
    return table


def cpc_distribution(cfg: Config) -> pd.DataFrame:
    """Patients per CPC category (1-5, plus missing), overall and by discovery/confirmation subset.
    Counts only. Written to results/cohort_cpc_distribution.csv."""
    paths = Paths.from_config(cfg)
    outcomes = load_outcomes(cfg).copy()
    outcomes["cpc"] = outcomes["cpc"].map(lambda v: "missing" if pd.isna(v) else str(int(v)))
    if paths.split_table.exists():
        outcomes = outcomes.merge(pd.read_parquet(paths.split_table), on="patient_id", how="left")
    else:
        outcomes["subset"] = "all"
    table = outcomes.groupby(["cpc", "subset"]).size().unstack("subset", fill_value=0)
    table["total"] = table.sum(axis=1)
    paths.results.mkdir(parents=True, exist_ok=True)
    table.to_csv(paths.results / "cohort_cpc_distribution.csv")
    return table
