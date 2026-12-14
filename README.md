# eeg-tda-cpc

Proof-of-concept: do post-cardiac-arrest CPC groups differ in the **topology of their
connectivity-state clouds** (and in how those states are traversed over time), beyond classical EEG
measures? Debiased wPLI per 30/60 s window -> one point cloud per patient -> persistent homology
(H0 + H1 landscapes), with a temporal recurrence endpoint, strong benchmarks, and a locked
discovery/confirmation design.

Project plan: [`docs/plan.md`](docs/plan.md). Stage map and checklist: [`docs/pipeline.md`](docs/pipeline.md).
How the private dataset maps on, and what it cannot support: [`docs/dataset.md`](docs/dataset.md).

## Status

Pipeline v2 (`docs/pipeline_v2.md`): within-window topology of the 19-electrode dwPLI^2 graph.
Stages are numbered in run order (`eegtda stages`): 0-7 run on the secure side, outcome-blind,
before the lock (cohort, harmonisation, windows, connectivity, topology, variability, benchmarks,
pilot diagnostics); 8 runs outside (validation simulations, then the lock); 9-10 run on the secure
side after the lock (statistics with one confirmation run, interpretation). Stages 0-7 are built
and tested end to end, including the pre-registered pilot decision rules and the masked export;
Stages 8 and 9 (v2) are next. See `docs/pipeline.md` for the stage map and status.

## Install

Needs a **64-bit Python 3.9 or newer** (the secure environment has 3.9) (a 32-bit Python is limited to about 2 GB of memory). Check
any machine first; this needs no packages and also runs on older Pythons:

```bash
python scripts/env_check.py      # versions, then "OK for the pipeline" or "NOT SUITABLE: ..."
```

Then install into a virtual environment in the repository folder (`.venv/` is git-ignored).
Windows, Git Bash (`py -0p` lists the installed Pythons; pick a 64-bit 3.9+ one, e.g. 3.12):

```bash
py -3.12 -m venv .venv
source .venv/Scripts/activate        # cmd: .venv\Scripts\activate.bat   PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python scripts/env_check.py
pytest
eegtda stages
```

Linux / macOS: `python3 -m venv .venv && source .venv/bin/activate`, then the same `pip install`.
Activate the venv in every new terminal before running `eegtda`.

Heavy libraries are imported lazily inside functions, so the plumbing and tests run without them.

## Layout

```
configs/
  default.yaml              all non-decision parameters ("proposed" values are flagged)
  decisions.yaml            the decisions the pilot must fix (options + proposals)
  decisions.locked.yaml     audit trail of locks (commit this)
docs/                       plan.md, pipeline.md, dataset.md
scripts/                    inspect_edf_structure.py (header-only, privacy-preserving EDF summary)
src/eegtda/
  config.py decisions.py paths.py schemas.py pipeline.py cli.py
  cohort/          S0   metadata (covariates vs outcomes), coverage, split, reporting
  preprocessing/   S1   channel map, units, filter, re-reference
  windows/         S2   windowing, artifact QC, background (three suppression channel rules), amplitude
  connectivity/    S3   dwPLI^2, edge vectorisation, window benchmarks, sign-flip surrogate null
  topology/        S4   within-window graph topology, every candidate readout (candidates.py)
  temporal/        S5   window-to-window variability
  benchmarks/      S6   nuisance covariates and patient-level classical benchmarks
  pilot/           S7   pilot tests, decision rules (decide.py, configs/pilot_rules.yaml), masked export
  validation/      S8   simulated cohorts matched to the pilot export, run through Stage 9 (outside)
  stats/           S9   trend test, incremental value, sensitivities, plot data, export, confirmation guard
  interpretation/  S10  quantitative driver description, windows of interest
  plots/                core plots from the aggregate exports (python -m eegtda.plots)
  utils/                outcome guard, seeded RNGs, logging
tests/
data/{raw,interim,processed}/    not committed
results/                         not committed
```

## Workflow

1. Copy `configs/default.yaml` to `configs/local.yaml` (git-ignored), set `dataset.metadata_csv`, then
   `eegtda run 0 --config configs/local.yaml` - ingest, audit coverage by CPC, lock the split and pilot sample.
2. Commit `configs/pilot_rules.yaml` (the pre-registered rules). Run S1-S7 on the pilot subset with
   `--allow-proposed` (outcome-blind); S7 writes `results/pilot/proposed_locks.yaml`.
3. `python -m eegtda.pilot.export --config configs/local.yaml --allow-proposed`: only
   `results/export/pilot/` (counts under 5 masked, identifiers refused) leaves the secure side.
   Outside: `python -m eegtda.plots pilot results/export/pilot` draws the core pilot plots.
4. `eegtda decisions lock <name> <value> --rationale "..."` for each proposal (the file lists the
   commands); Stage 8 runs outside on the export:
   `python -m eegtda.validation run results/export/pilot --config configs/local.yaml --jobs 4`.
5. Run S1-S6 on everyone, then S9 on discovery (`python -m eegtda.stats.export --subset discovery`
   for the masked copy); `eegtda confirm` - **once**. Then `eegtda run 10`.

`eegtda decisions status` shows what is still unlocked.

## Data hygiene

Patient data never enters git: `data/` and `results/` are ignored. Only
`configs/decisions.locked.yaml` is meant to be committed.
