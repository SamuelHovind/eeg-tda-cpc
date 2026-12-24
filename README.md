# eeg-tda-cpc

Proof of concept on EEG after cardiac arrest. **Question:** do topological measures of the EEG give
reliable information that ordinary EEG measures do not? Two parts, judged separately:

1. **Coupling:** loops in the network between the 19 electrodes.
2. **Signal:** loops in the shape of the signal over time, one electrode at a time, minus linear surrogates.

Measures that pass are then tested once against CPC at discharge (1-2 / 3 / 4-5).

## The real run (secure side)

**What to import:** only the code (about 1 MB): `configs docs scripts src README.md pyproject.toml`.
Never `data/`, `results/`, `tests/` or `configs/local*.yaml`: they hold test data or refer to it.

```bash
python scripts/env_check.py                                  # must end with "OK for the pipeline"
export PYTHONPATH=src                                        # PowerShell: $env:PYTHONPATH = "src"
# write the full path to metadata.csv in configs/viking.yaml, then:
python -m eegtda.preflight --config configs/viking.yaml      # reads only, prints counts
python -m eegtda.study --config configs/viking.yaml --jobs 4 # outcome-blind part
python -m eegtda.study --config configs/viking.yaml --cpc    # the CPC test, once
```

* **Check the preflight counts before going on.** From earlier counts of the real data: 2799 files, 1258
  patients, all files found, 2612 files with all 19 electrodes; after Stage 0 about 551 patients
  selected. Clearly other numbers mean a wrong path or column.
* **Files:** `metadata.csv` lists each EDF and JSON. They are found by the listed path, relative to
  `metadata.csv` (or `dataset.data_dir`), else by name in any subfolder. If several files share the
  name and the folders do not settle it, the file counts as not found; it is never guessed. The data
  are only read, never changed.
* **Which data were used** and why the rest was not: `results/export/study/data_use.txt`. Every file and
  every patient is in exactly one line.
* No installation is needed. Required packages: numpy, scipy, pandas, pyarrow, PyYAML, joblib, ripser,
  scikit-learn (`pip install ripser` brings the last two). If one is
  missing and there is no internet, fetch it outside for Python 3.9 and carry the folder in:
  `pip download pandas pyarrow joblib ripser "numpy==2.0.2" -d wheels --python-version 39 --only-binary=:all: --platform win_amd64`
  (Linux: `--platform manylinux2014_x86_64`), then `pip install --no-index --find-links wheels pandas pyarrow joblib ripser`.
* Interrupted? Give the same command again; finished patients are skipped. Each stage shows a progress
  bar with the time left; `--status` in a second window shows all stages.
* New code after a run was started, before the CPC test: add `--new-version` once. Stages 0-3 and
  every loop calculation that did not change are kept, the rest is redone, and the old reports are moved to `results/earlier_version_1/`.
* The program picks the recording length, decides which measures go on, and refuses to run the CPC test
  twice or with changed code. Every rule is in `configs/m1_rules.yaml`.
* Results to take out: `results/export/study/` only (counts of 1-4 masked, checked for IDs, file names,
  dates). Read it first; `summary.txt` is the short version. Everything else contains patient IDs and
  stays inside. `--export` writes the folder again.

How it works: [`docs/pipeline.md`](docs/pipeline.md). The dataset and its limits:
[`docs/dataset.md`](docs/dataset.md).

## Development install

Needs a **64-bit Python 3.9 or newer** (the secure environment has 3.9) (a 32-bit Python is limited to about 2 GB of memory). Check
any machine first; this needs no packages and also runs on older Pythons:

```bash
python scripts/env_check.py      # versions, then "OK for the pipeline" or "NOT SUITABLE: ..."
```

To develop, install into a virtual environment in the repository folder (`.venv/` is git-ignored).
Windows, Git Bash (`py -0p` lists the installed Pythons; pick a 64-bit 3.9+ one, e.g. 3.12):

```bash
py -3.12 -m venv .venv
source .venv/Scripts/activate        # cmd: .venv\Scripts\activate.bat   PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
pytest
```

Linux / macOS: `python3 -m venv .venv && source .venv/bin/activate`, then the same `pip install`.
Activate the venv in every new terminal before running `eegtda`.

Heavy libraries are imported lazily inside functions, so the plumbing and tests run without them.

## Layout

```
configs/
  viking.yaml               the real run: fill in the path to metadata.csv
  m1_rules.yaml             every rule of the study: gates, recording length, CPC test
  default.yaml              all non-decision parameters ("proposed" values are flagged)
  decisions.yaml            the decisions the pilot must fix (options + proposals)
  decisions.locked.yaml     audit trail of locks (commit this)
docs/                       plan.md, pipeline.md, dataset.md
scripts/                    inspect_edf_structure.py (header-only, privacy-preserving EDF summary)
src/eegtda/
  study.py         the two study commands   milestone1.py  gates   cpc_test.py  the CPC test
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

## The older design

Stages 5-10, `configs/pilot_rules.yaml`, `eegtda decisions lock` and `eegtda confirm` belong to the
design before 2026-12-21 (60 window-level candidates). They still work with
`topology.legacy_candidates: true`, are not part of the study, and refuse to run with `viking.yaml`.

## Data hygiene

Patient data never enters git: `data/` and `results/` are ignored.
