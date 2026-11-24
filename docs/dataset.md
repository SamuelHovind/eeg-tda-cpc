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
| recording_key | `recording_key` | NOT unique in the real file (15 repeats); repeats get the EDF file stem appended |
| patient_key | `patient_key` | several EDFs per patient |
| edf_sequence | `edf_sequence` | NOT unique within a patient (1526 repeats); order is `file_order`, see below |
| sex | `sex` | |
| cpc | `cpc_discharge` | CPC **at discharge** |
| days_from_arrest | `days_from_arrest` | day resolution |
| edf_duration_s | `adf_duration_seconds` | **column is absent from the real file**; taken from the JSON sidecar (max sample_count / rate) |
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


## What the structure profile of the real data showed (counts only; `profile.json`, 2799 EDFs, 1258 patients)

| Finding | Consequence in the repo |
|---|---|
| No `adf_duration_seconds` column | optional canonical column; `edf_duration_s` = sidecar duration |
| 1526 repeated (patient, edf_sequence) pairs, 15 repeated recording_key values | not keys any more. `file_order` = rank by (days_from_arrest, edf_sequence, recording_key); `order_ambiguous` flags ties; repeated keys get a suffix, exact duplicate rows are dropped (all counted in the Stage 0 summary) |
| EDF header dates agree with `days_from_arrest` in 1534 of 1541 consecutive pairs | day order is trustworthy; header start time can break same-day ties (not read yet) |
| Scalp sampling rate 256 / 500 / 512 / 1000 / 1024 / 2000 / 2048 Hz, non-scalp channels also at 1 and 5 Hz | Stage 1 must read per-channel rates; every rate resamples to 128 Hz by an integer-ratio polyphase filter |
| 56 channel layouts; 19 scalp channels in 2612 EDFs, 8 in 168 (F3 F4 P3 P4 O1 O2 T3 T4) | `eeg_complete` is False for those; inclusion rule is an open decision (below) |
| Legacy T3/T4/T5/T6 in about a third of the scalp-channel labels, modern T7/T8/P7/P8 in the rest | aliased (already) |
| A few EDFs label channels `Fp1-Ref`, `F3-Ref`, ... | not yet mapped (Stage 1: strip the `-Ref` suffix) |
| 774 EDF+C files carry an annotation channel; the sidecar sometimes lists it | ignored in the layout signature |
| Median 1205 s of data per EDF, p75 7090 s, max 87552 s; median 1 EDF per patient | the sampling design assumed long recordings; see `cloud_size` below |
| All scalp channels in uV; one sampled file with median sigma over 500 uV | Stage 2 needs an absolute-scale sanity check |

Open decisions this raises (Stage 1/2 are blocked on the first two):
1. Patients whose only recordings lack the 19-channel layout (about 6 % of EDFs have 8 channels):
   exclude and report by CPC, or analyse on a reduced common montage as a sensitivity analysis.
2. `cloud_size` (300 windows of 30 s needs 2.5 h of clean data): the median patient has 20 min.
   Cloud size has to follow the coverage distribution, or the per-patient clouds are not comparable.
3. Mains frequency (50 or 60 Hz) is unknown without a site column.

## Day definition and the coverage check (decided 2026-11-24)

- `days_from_arrest` is whole calendar days since arrest; day 0 is the arrest date. Hours since
  arrest on day *d* therefore run from 24d - a to 24d - a + 24, with *a* = clock hour of the arrest
  (unknown). The 24-48 h epoch after arrest lies inside day 1 + day 2, so "days 1-2" is the
  natural superset; day 1 alone cannot stand in for it. Narrower than that needs the arrest time
  of day, which the metadata does not have.
- Only recordings with all 19 scalp channels are analysed (no imputation, no common-8 analysis).
  Stage 1 skips the rest and counts them. Patients without enough full-layout data are excluded
  by the Stage 6 `min_coverage_rule`, and the exclusions are reported by CPC.
- `scripts/coverage_counts.py` is a single-file, numpy-only, strictly read-only script for the
  secure side. It reads `metadata.csv` and the JSON sidecars (never the EDFs) and prints counts
  only (cells under 5 as `<5`): patients and recorded minutes of full-layout data per day and day
  span, longest single recording, recordings per patient, layout completeness by day, possible
  duplicate recordings, and the ratio of the two duration columns to the sidecar duration.
  Minutes are recorded minutes, an upper bound on usable minutes.
- Procedure: run it without `--with-cpc`, fix `min_coverage_rule` and `cloud_size` from the
  outcome-free tables, then run with `--with-cpc` to see who is excluded. The CPC tables are for
  reporting; the rule is not tuned on them.
- Long-monitoring section (`--long-min`, default 150): patients with at least that many
  complete-layout minutes over all days are compared with everyone else on recordings per patient,
  hours, minutes and longest file per patient, calendar days spanned, share of hours by day,
  sampling rate (a column per rate class), incomplete-layout recordings, patients "lost" by the
  full-layout rule (>= 150 min in some layout but fewer in complete ones), and sex. CPC (grouped
  1-2 / 3 / 4-5) is added only with `--with-cpc`. In this section a lone hidden cell also hides the
  smallest visible cell of its column (`*`), so it cannot be recovered by subtraction.
  Why it exists: about 55 patients hold most of the recorded hours (see the coverage results above);
  whether they differ from the 20-minute majority decides whether results on them can be carried
  over to the cohort. Recording length is probably outcome-dependent, so read it as a comparability
  check, not as an effect.
