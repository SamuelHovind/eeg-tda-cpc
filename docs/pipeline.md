# Pipeline map

> Pipeline v2 (docs/pipeline_v2.md) replaces the per-patient clouds; Stages 6 and 8 below are v1 and retired.

`eegtda stages` prints the live registry (`src/eegtda/pipeline.py`). "Blind" = runs inside the
outcome guard. "Needs" = decisions that must be locked (or proposed, with `--allow-proposed`).

| # | Stage | Entry module | Scope | Blind | Needs | Reads | Writes |
|--:|---|---|---|:-:|---|---|---|
| 0 | Cohort, audit, split | `cohort.stage` | global | no | - | metadata.csv + JSON sidecars | `interim/cohort/{recordings,patients,outcomes,coverage,split,pilot}.parquet` |
| 1 | Signal harmonisation | `preprocessing.stage` | patient | yes | - | EDFs (all of a patient's recordings) | `interim/harmonized/{recording_id}.npy` (19 x T, float32 uV, 128 Hz) + `.json` |
| 2 | Windows, QC, background | `windows.stage` | patient | yes | window_length_s, window_overlap, reference | harmonised EEG | `interim/windows/{pid}.parquet` |
| 3 | Connectivity + window benchmarks | `connectivity.stage` | patient | yes | window_length_s, reference, band, sub_epoch_design | harmonised EEG, windows | `interim/connectivity/{pid}.npz`, windows (+benchmark cols) |
| 4 | Reliability pilot | `pilot.stage:run_reliability` | global | yes | - | pilot patients, S1-S3 at candidates | `results/pilot/` + proposals |
| 5 | Metric / projection check | `pilot.stage:run_metric_check` | global | yes | window_length_s, band, sub_epoch_design | pilot Z | `results/pilot/` + proposals |
| 6 | Sample patient clouds | `sampling.stage` | patient | yes | suppressed_windows_in_primary_cloud, sampling_bins, cloud_size, n_subsamples, min_coverage_rule | windows | `processed/clouds/{pid}.npz` |
| 7 | Within-window graph topology (v2, docs/pipeline_v2.md) | `topology.stage` | patient | yes | band, landscape_grid, landscape_n_levels, n_windows_per_patient, persistent_laplacian_pairs | Stage 3 `z_{band}`, halves, usable | `processed/topology/{pid}.npz` (or `.excluded.json`) |
| 8 | Temporal endpoint | `temporal.stage` | patient | yes | window_length_s, recurrence_* | Z, windows (original order) | `processed/temporal/{pid}.parquet` |
| 9 | Patient benchmarks | `benchmarks.stage` | patient | yes | window_length_s, band | Z, windows | `processed/benchmarks/{pid}.parquet` |
| 10 | Pipeline validation | `validation.stage` | global | yes | - | pilot segments | `results/validation/` |
| 11 | Statistics (group curves, joint test, incremental value, held-out classification) | `stats.stage:run_discovery` / `run_confirmation` | global | no | outcome_coding, covariate_set, h0_h1_weighting, landscape_n_components (+ all, for confirmation) | topology + benchmarks + temporal tables, outcomes | `results/stats/{discovery,confirmation}/` (see docs/stage11.md) |
| 12 | Interpretation (quantitative, no human review) | `interpretation.stage` | global | no (Mapper atlas is blind) | - | all | `results/interpretation/` |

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
- [x] 1. `preprocessing.edf` (memory-mapped EDF reader), `resample`, `harmonize` (see below)
- [x] 2. `windows.windowing`, `artifacts`, `background`, `stage` (absolute uV rules; see below)
- [x] 3a. `connectivity.dwpli.dwpli_matrix` (Hann sub-epochs, optional overlap; see docs/dwpli_subepochs.md)
- [ ] 3b. `connectivity.window_benchmarks`, `connectivity.stage`
- [ ] 4-5. `pilot.reliability`, `decision_rules` (pre-register `pilot.reliability_ratio_floor` first), `metric_check`
- [ ] 10. `validation.simulation` (surrogates and Gaussian null already implemented)
- [ ] 6. `sampling.clouds`
- [~] 7. `topology.normalize`, `landscapes`, `persistence.rips_diagrams`/`patient_topology` (use_pca=false) done; `readouts`, `stage` pending
- [ ] 6b. `sampling` (clouds, subsamples, coverage rule) feeds Stage 7
- [ ] 8. `temporal.*` (confirm the working definition of R_i(lag) in `recurrence.py`)
- [ ] 9. `benchmarks.patient_level`
- [x] 11. `stats.{inputs,frozen,curves,primary,models,incremental,classification,secondary,sensitivity,figures,analysis,stage}` (tested on synthetic cohorts; waits for Stage 7-9 outputs)
- [~] 12. `interpretation.driver_description`, `windows_of_interest` done; `mapper_atlas`, `stage` pending (blinded review removed)

Already implemented and tested: Stage 11 (on synthetic cohorts with real persistence), the Stage 7 primitives, Stage 0 (on a synthetic dataset shaped like the real one), the dwPLI estimator, config loading, decision locking, stage registry/CLI, outcome-blind
guard, one-shot confirmation guard, edge vectorisation, outcome coding, seeded RNGs, phase-randomised
surrogates, Gaussian null.

## Data layout

Per-patient artifacts are keyed by `patient_id` so every per-patient stage fans out with joblib
(or one job per patient on a cluster: `eegtda run <stage> --patient <pid>`). Nothing under `data/`
or `results/` is committed; `configs/decisions.locked.yaml` is.


## Stage 1 as built

Per recording and channel: EDF read at the channel's own rate -> unit to uV -> polyphase resample
to 128 Hz with a FIR designed so that nothing that can alias into the 0.5-45 Hz band survives
(flat to 45 Hz, 80 dB down from 83 Hz on) -> zero-phase 4th-order Butterworth band-pass -> notch
at 50 and 60 Hz (the site, hence the mains frequency, is unknown). All seven rates in the data
(256, 500, 512, 1000, 1024, 2000, 2048 Hz) reduce to integer up/down ratios. Output is one
memory-mappable `(19, T)` float32 array per EDF in CHANNELS_1020 order plus a JSON with source
rate, units, filters and `reference: recording (none applied)`.

- **No re-reference in Stage 1.** The scheme is the locked decision `reference`, taken after the
  pilot. Stage 1 keeps the recording's own reference and `harmonize.apply_reference(data, scheme)`
  (average or Laplacian) is applied when Stages 2-3 load a window, so the decision never forces a
  re-read of the EDFs. Hence `reference` moved from Stage 1's `requires` to Stages 2 and 3.
- **Recordings without all 19 scalp channels are not written** (3 of the 16 fixtures; 168 of 2799
  real EDFs have 8 channels). They are counted by reason in the log, never named. Whether such
  patients are excluded or analysed on a common-montage sensitivity set is an open decision.
- **Speed.** About 1000 recorded seconds per second per core at 2000 Hz (a 24 h file in under 2
  minutes), memory bounded by chunking (5 min chunks with 5 s margins, reflected at file ends).
- **Mains and rate checks.** `preprocessing.rate_check` / `scripts/check_sampling_rate.py` compare
  the declared rate with the position of the mains line; on the real data headers and sidecars
  agree for all 2799 files.


## Stage 2 as built

**Windows.** Complete windows of `window_length_s`, starting at multiples of the hop
`length x (1 - window_overlap)`, never across two files. `window_overlap` (new decision, options 0
and 0.5, proposed 0) is the overlap BETWEEN analysis windows. It is not the sub-epoch overlap
INSIDE a window (`sub_epoch_design`), which is what the pink-noise simulation showed to halve the
estimator noise. Overlapping windows share samples, so neighbouring estimates are correlated and
the number of independent points does not grow with the number of windows. The option buys finer
time resolution and more lagged pairs for the temporal endpoint. `non_overlapping_subset(table)`
gives a greedy set of windows that share no samples, for drawing clouds (Stage 6) so every patient's
points stand on the same footing; `contiguous_runs(table)` gives runs of consecutive valid windows
for Stage 8 (a lag of k windows is k hops). Compare 0 and 0.5 outcome-blind in the pilot.

**Time columns.** `days_from_arrest` and `clock_hour` (hour of day from the EDF header start time;
the header date is never read) are filled. `t_since_rosc_h` and `clock_bin` stay missing until the
days_from_arrest -> epoch decision exists (docs/dataset.md).

**Artifact flags** (dropped, never interpolated; all thresholds absolute and proposed):
`flatline` (a channel constant in the native signal for a 5 s bin, or window std under 0.1 uV),
`extreme_amplitude` (any |x| above 500 uV), `high_frequency` (median over channels of power in
30-45 Hz over 1-45 Hz above 0.5), `line_noise` (mains-line power share above 0.3). Flat channels and
mains are measured in Stage 1, on the native signal and before the notch, and saved per 5 s next
to the harmonized array (`{recording_id}.qc.npz`). `electrode_pop`, `ecg`, `bad_channel` are not
implemented. The flatline limit is 0.1 uV and not 1 uV on purpose: deeply suppressed EEG has a std
of about 0.5-3 uV, and suppressed windows are data (decision `suppressed_windows_in_primary_cloud`).

**Background class** from absolute microvolt rules on the re-referenced window: suppression is a
stretch where every channel's peak-to-peak amplitude over 0.25 s is under 10 uV for at least
0.5 s. Class by suppressed share: >= 0.9 suppressed; >= 0.5 with at least 2 bursts burst_suppression;
>= 0.1 discontinuous; else continuous. Automated and unreviewed, so a descriptive benchmark and not
a label. The cut-offs are in `windows.background` and depend on the montage, hence on `reference`.

Output: `interim/windows/{pid}.parquet` with `schemas.WINDOW_COLUMNS`.
