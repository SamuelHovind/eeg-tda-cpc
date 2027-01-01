# 1. Overview and how to run

## The project
A proof of concept: topological data analysis (TDA) of EEG recorded after cardiac arrest (VIKING data).

**Question:** do topological measures of the EEG give reliable information that ordinary EEG measures do not?

It is answered in two parts, each with its own verdict:

| Part | One dot is | A loop is |
|---|---|---|
| **Coupling** | one of the 19 electrodes | a ring of coupled electrodes without shortcuts across it |
| **Signal** | one moment of one electrode | a pattern the signal keeps returning to |

Two things are answered per part:
- **The verdict:** do the loops add to the ordinary measures in explaining the outcome (CPC at discharge: 1-2 / 3 / 4-5)? Five characteristics are tested with one shared correction: how many loops, the longest, the total length, the spread of the lengths, and the place (how early or late they appear).
- **Feasibility:** how do seven topological measures perform (repeatable, own information, relation to CPC, added value)?

The CPC test is run once, and only for measures that are repeatable.

"Not shown" is also a valid answer. It does not prove that nothing is there, because the number of patients limits what can be found. A high loop score does not prove that there is a ring either. The rules for reading both are in document 2 and are fixed before the CPC test.

## The other documents
| Document | Answers |
|---|---|
| 2. What the program does | What happens from EEG file to report? What do the names in the report mean? |
| 3. Why it is built this way | Why these choices, and what was rejected? |
| 4. Data and limitations | What are the data, and what can they not tell us? |
| 5. Mathematics | Exact definitions |
| 6. Ordinary measures and sources | What is topology compared with, and why? |

## How to run (secure side, Linux, Python 3.9 or newer)
All commands are given in the program folder.

**1. Prepare.** Needs numpy, scipy, pandas, pyarrow, joblib, PyYAML, ripser and scikit-learn. matplotlib is only for the head map and the loop figures.
```bash
source ~/tda-env/bin/activate
export PYTHONPATH=src OMP_NUM_THREADS=1
python scripts/env_check.py        # last line starts with "OK for the pipeline"
```
**2. Point to the data.** Set `metadata_csv` in `configs/viking.yaml` to the full path of `manifest.csv`. EDF and JSON files are found automatically in or below its folder.

**3. Check the data.** Only reads, prints counts.
```bash
python -m eegtda.preflight --config configs/viking.yaml   # ends with "preflight OK"
```
Expected: 2799 files, 1258 patients, 2612 files with all 19 electrodes. Clearly other numbers mean a wrong path or column. (After Stage 0, about 551 patients are selected.)

**4. Small test.** 20 patients, in folders of its own (`..._test`). It cannot run the CPC test. Its files must not be taken out; delete the test folders afterwards.
```bash
python -m eegtda.study --config configs/viking.yaml --jobs 2 --limit 20
rm -r data/interim_test data/processed_test results_test
```
**5. Run the main part.** It never uses CPC to judge a measure.
```bash
nohup python -m eegtda.study --config configs/viking.yaml --jobs 2 > study.log 2>&1 &
```
The command prints only a job number; the text goes to `study.log`. A second start in the same output folder is refused. Start with 2 jobs, because Stage 1 needs up to about 2.2 GB per job for 24-hour files. From Stage 3 it can be stopped with `kill %1` (same terminal) or `pkill -f eegtda.study`; wait two minutes, then start it again with 4 jobs.

**6. Follow it.** Shows progress, never results. After Stage 1 it also says how many files have an electrode without signal from start to end. If a line starts with "LOOK" and the number is large, stop the run and find out why: no minute of these files can be used (document 4).
```bash
python -m eegtda.study --config configs/viking.yaml --status
```
**Before step 7: read the checks.** Section 3 of `results/export/study/data_use.txt` holds four counts that say how far the results can be trusted, and `summary.txt` says whether the two extra exploratory tests go on. How to read them: document 2.

**7. Run the CPC test, once,** when status shows "part 1 finished: True" and `results/export/study/summary.txt` has been read.
```bash
python -m eegtda.study --config configs/viking.yaml --cpc
```
After this, neither part can be run again in the same output folder.

The same command also gives the two extra exploratory tests. Report both, whatever they show. They cannot change a verdict.

**Do not use the separate scripts of version 1.1.4** (`exploratory_loops.py`, `extra_checks.py`). They are part of the program now. `exploratory_loops.py` would also print a wrong smallest odds ratio.

**8. Extra tables, if wanted.** Description only, no p-values, and they change nothing in the study.
```bash
python scripts/head_map.py --config configs/viking.yaml --jobs 4      # signal part per electrode and region
python scripts/topology_steps.py --config configs/viking.yaml         # ordinary measures, building blocks and loops, step by step
python scripts/loop_figures.py results/export/study/cpc_test.json     # mean persistence image, landscape and Betti-1 curve per CPC group
```
`loop_figures.py` needs matplotlib and reads only the exported file, so it can also be run on another computer. The figures are description only. CPC 3 has few patients, so its panels look more uneven and stronger in colour by chance.

## Good to know
| Situation | What to do |
|---|---|
| It stopped | Give the same command again. Finished patients are kept |
| "... stopped by a program error" | Give the same command again; those patients are tried once more. The run stops before the recording length is chosen if more than 1 % of the patients failed. If it stays, see `results/failures/`; `--accept-failed` goes on without them |
| "another set of patients" | Some files could not be reached, or the metadata changed. Check the drive and give the command again |
| New terminal | Repeat the `source` and `export` lines first |
| Changed code or settings | The program refuses to continue in the old output folder. Use new, empty output folders (`paths` in `configs/viking.yaml`) |
| Which data were used, and why not the rest | `results/export/study/data_use.txt` |
| Write the export folder again | `--export` |
| Time | Roughly 6-12 hours for about 551 patients (estimate from test data). The 10-second pieces add about half a minute per patient and job |

**Until the main part has finished,** do not change code or settings. **After the CPC test,** the method can no longer be changed without having seen results.

## What may leave the secure side
Only `results/export/`. Counts of 1-4 are shown as "<5" ("*" hides a number from which such a count could be worked out), and the program checks the text for IDs, file names and dates. Read it before exporting. Everything else in `data/` and `results/` contains patient IDs and stays inside.
