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
side after the lock (statistics with one confirmation run, interpretation). Stages 0-6 are built
and tested end to end; Stage 7 has the electrode-strength gate; Stages 8 and 9 (v2) are next. See
`docs/pipeline.md` for the stage map and status.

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
  windows/         S2   windowing, artifact QC, ACNS-style background
  connectivity/    S3   dwPLI, edge vectorisation, window benchmarks
  pilot/           S4-5 split-half reliability, decision rules, metric/PCA check
  sampling/        S6   equal-size clouds, occupancy-equalised and continuous-only variants
  topology/        S7   Rips (maxdim=1), landscapes/Betti curves, scale normalisation, readouts
  temporal/        S8   recurrence R_i(lag), autocorrelation comparators
  benchmarks/      S9   patient-level classical benchmarks
  validation/      S10  spectrum-preserving surrogates, simulation, Gaussian null (sensitivity)
  stats/           S11  group curves, joint landscape test, incremental value, held-out classification, sensitivities, confirmation guard
  interpretation/  S12  quantitative driver description, windows of interest, Mapper atlas
  utils/                outcome guard, seeded RNGs, logging
tests/
data/{raw,interim,processed}/    not committed
results/                         not committed
```

## Workflow

1. Copy `configs/default.yaml` to `configs/local.yaml` (git-ignored), set `dataset.metadata_csv`, then
   `eegtda run 0 --config configs/local.yaml` - ingest, audit coverage by CPC, lock the split and pilot sample.
2. Run S1-S3, then S4/S5/S10 on the pilot subset with `--allow-proposed` (outcome-blind).
3. `eegtda decisions lock <name> <value> --rationale "..."` for each pilot decision.
4. Run S1-S3 on everyone, then S6-S9, then S11 on discovery; lock the remaining choices.
5. `eegtda confirm` - **once**. Then `eegtda run 10` for interpretation.

`eegtda decisions status` shows what is still unlocked.

## Data hygiene

Patient data never enters git: `data/` and `results/` are ignored. Only
`configs/decisions.locked.yaml` is meant to be committed.
