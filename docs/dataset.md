# Dataset notes

How the private dataset maps onto the pipeline, and what it can and cannot support. No patient
data is in this repository; everything below is structure only.

## Inputs

```
<dataset root>/
  metadata.csv          one row per EDF
  <edf files>           referenced by metadata.csv: edf_file
  <json sidecars>       one per EDF, referenced by metadata.csv: json_file
```

`metadata.csv` columns (canonical name -> header, configurable under `dataset.columns`):

| Canonical | Header in file | Notes |
|---|---|---|
| edf_file, json_file | `edf_file`, `json_file` | resolved relative to metadata.csv's folder, else by file name |
| recording_key | `recording_key` | unique per EDF |
| patient_key | `patient_key` | several EDFs per patient |
| edf_sequence | `edf_sequence` | order of the EDFs within a patient |
| sex | `sex` | |
| cpc | `cpc_discharge` | CPC **at discharge** |
| days_from_arrest | `days_from_arrest` | day resolution |
| edf_duration_s | `adf_duration_seconds` | spelled "adf_" in the file; edit the config if it is a typo |
| recording_duration_s | `recording_duration_seconds` | meaning vs. the EDF duration to be confirmed |

JSON sidecar: `{"channels": [{label, physical_dimension, physical_min/max, digital_min/max,
sample_count, samples_per_data_record, sampling_rate_hz}, ...]}`.

Channels: 19 scalp channels (Fp1, Fp2, F7, F3, Fz, F4, F8, T3, C3, Cz, C4, T4, T5, P3, Pz, P4, T6,
O1, O2) + EKG, EMG1-3, A1, A2, MK. Old names are aliased to modern ones (T3->T7, T4->T8, T5->P7,
T6->P8) in `dataset.channel_aliases`; only the 19 scalp channels enter connectivity.

## Running Stage 0 locally

```bash
copy configs\default.yaml configs\local.yaml        # local.yaml is git-ignored
# edit configs\local.yaml:  dataset.metadata_csv: "D:/path/to/metadata.csv"
eegtda run 0 --config configs/local.yaml
```

Written to `data/interim/cohort/`: `recordings.parquet` (one row per EDF, incl. channel-layout
summary from the JSON), `patients.parquet` (outcome-blind), `outcomes.parquet` (CPC; guarded),
`coverage.parquet`, `split.parquet`, `pilot.parquet`. Reports (counts only) go to `results/`.
Error messages contain counts and row numbers, never IDs or file names.

## Things the metadata does not support, and what the repo does about them

These change the plan as written; they need a decision.

1. **Time since ROSC is only known in days.** The plan's 24-48 h epoch and 6-hour clock bins need
   hour resolution, and `days_from_arrest` counts from arrest, not ROSC. Options: use
   recordings with a given `days_from_arrest` as the epoch; or recover within-file timing from
   EDF header timestamps if they are real (or consistently shifted) and anchor them with
   `days_from_arrest`. Until decided, `cohort.reporting.flow_table` and the `sampling_bins`
   decision are blocked, and coverage is tabulated per day.
2. **No site column.** Site-stratified permutation tests, held-out-site confirmation and per-site
   mains/hardware handling are not possible as planned. The split is a patient-level random split
   stratified by CPC. The channel-layout signature (`layout_id`: channel order + sampling rates)
   is a hardware proxy and is used to stratify the pilot, but it is not a substitute for site:
   hospital effects remain the largest uncontrolled confounder.
3. **Only `sex` as covariate.** No age, shockable rhythm, TTM, sedation, cause of death, time of
   withdrawal of life-sustaining therapy, or reason the EEG ended. The "adjust for covariates" and
   "exclude non-neurological CPC 5" analyses need these columns, or an explicit statement that
   they cannot be done.
4. **CPC is at discharge.** In-hospital deaths and withdrawal of care are folded into CPC 5; the
   self-fulfilling-prophecy concern (clinicians use EEG when deciding to withdraw) applies in
   full. CPC timing should be stated in any write-up.
5. **Several EDFs per patient, gaps unknown.** Stages 1-3 run per recording (patient stages loop
   over a patient's recordings). Time between files is only known at day resolution, so lagged
   pairs in the temporal endpoint (Stage 8) must never span a file boundary.
6. **Two durations.** `adf_duration_seconds` vs `recording_duration_seconds` (and the JSON-derived
   `json_duration_s`) are all stored; what the difference means (pauses, EDF+D gaps, wall-clock
   vs. recorded time) should be confirmed before using them for coverage rules.
7. **Units and layouts vary by file.** `recordings.parquet` flags EEG channels not in uV
   (`eeg_unit_scale_to_uv`), mixed sampling rates, and incomplete 19-channel sets
   (`eeg_complete`). Absolute microvolts matter (suppression and artifact thresholds), so check
   these counts before Stage 1.
