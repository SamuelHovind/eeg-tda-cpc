# eeg-tda-cpc

Proof of concept on EEG after cardiac arrest. **Question:** do topological measures of the EEG give
reliable information that ordinary EEG measures do not? Two parts with separate verdicts:

1. **Coupling:** loops in the network between the 19 electrodes.
2. **Signal:** loops in the shape of the signal over time, one electrode at a time, minus linear surrogates.

Each part has five main measures of its loops (number, longest, total length, spread of the lengths, place), tested once with
one shared correction: do they add to the ordinary measures in explaining CPC at discharge? A feasibility table shows how
seven topological measures perform.

## Run

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1
python scripts/env_check.py                                             # must end with "OK for the pipeline"
# write the full path to manifest.csv in configs/viking.yaml, then:
python -m eegtda.preflight --config configs/viking.yaml                 # reads only, prints counts
python -m eegtda.study --config configs/viking.yaml --jobs 2 --limit 20 # small test in folders of its own
python -m eegtda.study --config configs/viking.yaml --jobs 2            # part 1, never uses CPC to judge
python -m eegtda.study --config configs/viking.yaml --status            # progress, no results
python -m eegtda.study --config configs/viking.yaml --cpc               # the CPC test, once
```

Only `results/export/` may leave the secure side; read it first. Everything else holds patient IDs.
Details, and what to do when something stops: [docs/1_overview_and_how_to_run.md](docs/1_overview_and_how_to_run.md).

Needs 64-bit Python 3.9 or newer with numpy, scipy, pandas, pyarrow, PyYAML, joblib, scikit-learn and
ripser (matplotlib only for the head map).

## Layout

```
configs/      viking.yaml (path to the data), default.yaml (all settings), m1_rules.yaml (the rules)
docs/         1 how to run, 2 what it does and what the names mean, 3 why, 4 data and limits,
              5 mathematics, 6 ordinary measures and sources
scripts/      env_check.py; head_map.py and topology_steps.py: extra tables after the study
src/eegtda/   study.py       the command: order, locks, export
              pipeline.py    Stages 0-4 per patient, restart
              cohort/        Stage 0, counts and masking
              preprocessing/ Stage 1    windows/ Stage 2    connectivity/ Stage 3    topology/ Stage 4
              benchmarks/    the ordinary measures
              milestone1.py  repeatability; which measures go on      cpc_test.py  the CPC test
              exploratory.py two extra exploratory tests           checks.py    counts to read before the CPC test
              stats/, export.py
tests/        made-up data only; run with `pytest` (not needed on the secure side)
```
