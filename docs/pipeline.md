# Pipeline map

`eegtda stages` prints the live registry (`src/eegtda/pipeline.py`). "Blind" = runs inside the
outcome guard. "Needs" = decisions that must be locked (or proposed, with `--allow-proposed`).

| # | Stage | Entry module | Scope | Blind | Needs | Reads | Writes |
|--:|---|---|---|:-:|---|---|---|
| 0 | Cohort, audit, split | `cohort.stage` | global | no | - | metadata.csv + JSON sidecars | `interim/cohort/{recordings,patients,outcomes,coverage,split,pilot}.parquet` |
| 1 | Signal harmonisation | `preprocessing.stage` | patient | yes | reference | EDFs (all of a patient's recordings) | `interim/harmonized/{recording_id}-raw.fif` |
| 2 | Windows, QC, background | `windows.stage` | patient | yes | window_length_s | harmonised EEG | `interim/windows/{pid}.parquet` |
| 3 | Connectivity + window benchmarks | `connectivity.stage` | patient | yes | window_length_s, band, sub_epoch_design | harmonised EEG, windows | `interim/connectivity/{pid}.npz`, windows (+benchmark cols) |
| 4 | Reliability pilot | `pilot.stage:run_reliability` | global | yes | - | pilot patients, S1-S3 at candidates | `results/pilot/` + proposals |
| 5 | Metric / projection check | `pilot.stage:run_metric_check` | global | yes | window_length_s, band, sub_epoch_design | pilot Z | `results/pilot/` + proposals |
| 6 | Sample patient clouds | `sampling.stage` | patient | yes | suppressed_windows_in_primary_cloud, sampling_bins, cloud_size, n_subsamples, min_coverage_rule | windows | `processed/clouds/{pid}.npz` |
| 7 | Persistent homology | `topology.stage` | patient | yes | use_pca, pca_n_components, landscape_grid, landscape_n_levels | Z, clouds | `processed/topology/{pid}.npz` |
| 8 | Temporal endpoint | `temporal.stage` | patient | yes | window_length_s, recurrence_* | Z, windows (original order) | `processed/temporal/{pid}.parquet` |
| 9 | Patient benchmarks | `benchmarks.stage` | patient | yes | window_length_s, band | Z, windows | `processed/benchmarks/{pid}.parquet` |
| 10 | Pipeline validation | `validation.stage` | global | yes | - | pilot segments | `results/validation/` |
| 11 | Statistics | `stats.stage:run_discovery` / `run_confirmation` | global | no | outcome_coding, covariate_set, h0_h1_weighting (+ all, for confirmation) | all tables + outcomes | `results/stats/` |
| 12 | Interpretation | `interpretation.stage` | global | no (Mapper atlas is blind) | - | all | `results/interpretation/` |

## Typical session

```bash
eegtda stages
eegtda run 0                                        # audit + split (outcome-linked, descriptive)
eegtda run 1 --subset pilot --allow-proposed --jobs 8
eegtda run 2 --subset pilot --allow-proposed --jobs 8
eegtda run 3 --subset pilot --allow-proposed --jobs 8
eegtda run 4 --allow-proposed; eegtda run 5 --allow-proposed; eegtda run 10 --allow-proposed
eegtda decisions lock window_length_s 30 --rationale "split-half ratio ... (results/pilot/...)"
eegtda decisions status
# ... lock the rest, run S1-S3 on everyone, then S6-S9, then S11 on discovery ...
eegtda confirm                                      # exactly once
eegtda run 12
```

## Implementation checklist

Everything under `src/eegtda/` except the plumbing is a typed stub that raises `NotImplementedError`.
Suggested order:

- [x] 0. `cohort.metadata` ingestion, `preprocessing.channels` mapping, `split` (CPC-stratified), pilot, coverage per day
- [ ] 0b. `reporting.flow_table` - blocked on the days_from_arrest -> epoch decision (docs/dataset.md)
- [ ] 1. `preprocessing.harmonize` (per recording; channel mapping and unit scaling already exist)
- [ ] 2. `windows.windowing`, `artifacts`, `background` (absolute uV rules)
- [x] 3a. `connectivity.dwpli.dwpli_matrix` (Hann sub-epochs, optional overlap; see docs/dwpli_subepochs.md)
- [ ] 3b. `connectivity.window_benchmarks`, `connectivity.stage`
- [ ] 4-5. `pilot.reliability`, `decision_rules` (pre-register `pilot.reliability_ratio_floor` first), `metric_check`
- [ ] 10. `validation.simulation` (surrogates and Gaussian null already implemented)
- [ ] 6. `sampling.clouds`
- [ ] 7. `topology.*`
- [ ] 8. `temporal.*` (confirm the working definition of R_i(lag) in `recurrence.py`)
- [ ] 9. `benchmarks.patient_level`
- [ ] 11. `stats.primary`, `incremental`, `secondary`, `sensitivity`
- [ ] 12. `interpretation.*`

Already implemented and tested: Stage 0 (on a synthetic dataset shaped like the real one), the dwPLI estimator, config loading, decision locking, stage registry/CLI, outcome-blind
guard, one-shot confirmation guard, edge vectorisation, outcome coding, seeded RNGs, phase-randomised
surrogates, Gaussian null.

## Data layout

Per-patient artifacts are keyed by `patient_id` so every per-patient stage fans out with joblib
(or one job per patient on a cluster: `eegtda run <stage> --patient <pid>`). Nothing under `data/`
or `results/` is committed; `configs/decisions.locked.yaml` is.
