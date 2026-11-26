# Pipeline map

> Pipeline v2 (docs/pipeline_v2.md) replaces the per-patient clouds; Stage 6 below is v1 and retired.

`eegtda stages` prints the live registry (`src/eegtda/pipeline.py`). "Blind" = runs inside the
outcome guard. "Needs" = decisions that must be locked (or proposed, with `--allow-proposed`).

| # | Stage | Entry module | Scope | Blind | Needs | Reads | Writes |
|--:|---|---|---|:-:|---|---|---|
| 0 | Cohort, audit, split | `cohort.stage` | global | no | - | metadata.csv + JSON sidecars | `interim/cohort/{recordings,patients,outcomes,coverage,split,pilot}.parquet` |
| 1 | Signal harmonisation | `preprocessing.stage` | patient | yes | - | EDFs (all of a patient's recordings) | `interim/harmonized/{recording_id}.npy` (19 x T, float32 uV, 128 Hz) + `.json` |
| 2 | Windows (2 scales), sub-epoch QC, background | `windows.stage` | patient | yes | window_length_s, variability_window_s, reference, band, sub_epoch_design, clean_subepoch_fraction | harmonised EEG | `interim/windows/{pid}.parquet` |
| 3 | Connectivity per window and band (v2) | `connectivity.stage` | patient | yes | reference, band, sub_epoch_design, clean_subepoch_fraction, subepoch_count_rule | harmonised EEG, window table | `interim/connectivity/{pid}.npz` (z, halves, usable, n_used per band and scale); window table + benchmark columns |
| 4 | Reliability pilot | `pilot.stage:run_reliability` | global | yes | - | pilot patients, S1-S3 at candidates | `results/pilot/` + proposals |
| 5 | Metric / projection check | `pilot.stage:run_metric_check` | global | yes | window_length_s, band, sub_epoch_design | pilot Z | `results/pilot/` + proposals |
| 6 | Sample patient clouds | `sampling.stage` | patient | yes | suppressed_windows_in_primary_cloud, sampling_bins, cloud_size, n_subsamples, min_coverage_rule | windows | `processed/clouds/{pid}.npz` |
| 7 | Within-window graph topology (v2, docs/pipeline_v2.md) | `topology.stage` | patient | yes | band, landscape_grid, landscape_n_levels, analysis_minutes, window_length_s, persistent_laplacian_pairs | Stage 3 `z_{band}`, halves, usable | `processed/topology/{pid}.npz` (or `.excluded.json`) |
| 8 | Window-to-window variability (v2) | `temporal.stage` | patient | yes | band, variability_window_s, analysis_minutes, landscape_grid, landscape_n_levels | Stage 3 `_var` arrays, window table | `processed/temporal/{pid}.parquet` (or `.excluded.json`) |
| 9 | Benchmarks and nuisance covariates (v2) | `benchmarks.stage` | patient | yes | band | Stage 7 selected windows, Stage 2/3 window table and arrays, Stage 0 recordings | `processed/benchmarks/{pid}.parquet` (or `.excluded.json`); `collect` -> `processed/benchmarks.parquet` |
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
- [x] 3b. `connectivity.window_benchmarks`, `surrogate_null`, `stage` (pipeline v2, see below)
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


## Stage 0 analysis set as built (2026-11-26)

Stage 0 marks every recording (recordings.parquet): `header_start_s` (EDF header time of day; the
date is never read), `in_analysis_days` (days_from_arrest in `cohort.analysis_days`, [1, 2]),
`duplicate_of` (same patient, day, layout, length and header start time as an earlier file; the
earlier one is kept), `possible_duplicate` (same but no readable start time; kept and counted),
`gap_from_previous_s` (start minus the end of the previous analysed file of the same day: 0 =
contiguous) and `analysed` = on an analysis day, all 19 channels, not a copy. Stages 1-3 only use
analysed recordings (Stage 1 counts the rest by reason). Patients get `n_analysed_recordings`,
`analysed_h` and `eligible` (at least one analysed recording); the split labels ineligible patients
`ineligible` and stratifies only the eligible ones, `--subset all` means every eligible patient, and
the pilot and the Stage 11 layout strata use analysed recordings only. A split made before this
rule is refused (eligibility differs); delete split.parquet and pilot.parquet and rerun Stage 0 if
no outcome-linked analysis has used it yet. `results/cohort_flow.csv`: patients and recordings at
each step by CPC group (1-2 / 3 / 4-5 / missing), cells 1-4 shown as "<5" (and one more cell
starred if only one is hidden in a row); rerun Stage 0 after Stage 7 to add the "enough usable
windows" step.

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


## Stage 2 as built (pipeline v2, 2026-11-24)

**Windows at two scales.** Non-overlapping windows that never span two files; the tail shorter
than a window is dropped. `scale = "primary"` uses `window_length_s` (proposed 60 s, Stages 7 and 9);
`scale = "variability"` uses `variability_window_s` (proposed 30 s, Stage 8). Both scales are in
one table, primary first, `window_id` running over all rows. v1's between-window overlap
(`window_overlap`), `overlap_prev`, `non_overlapping_subset` and `contiguous_runs` are removed.

**Sub-epoch QC.** For each band (`connectivity.bands_hz`) the window is cut into the dwPLI
sub-epochs of decision `sub_epoch_design` (now per band: proposed 2 s / 50 % for theta-alpha,
4 s / 50 % for delta). Every sub-epoch is checked with the artifact rules on the re-referenced
signal, plus the Stage 1 native-rate QC of the 5 s bins it touches. Columns per band:
`n_subepochs_{band}` (n_max), `k_{band}` = floor(`clean_subepoch_fraction` x n_max) (proposed
0.85: 50 of 59, 24 of 29, 11 of 14), `n_clean_{band}`, `clean_mask_{band}` ("1"/"0" per sub-epoch,
in order) and `usable_{band}` (n_clean >= K). `is_valid` = usable in the primary band. Stage 3 uses
exactly K clean sub-epochs from the mask. `artifact_flags` lists every flag raised by any sub-epoch.
One bad stretch now costs only the sub-epochs it touches: a 0.2 s artifact removes 2 of 59.

**Artifact rules** (unchanged, absolute, proposed): `flatline` (a channel constant in the native
signal for a 5 s bin, or std under 0.1 uV in the sub-epoch), `extreme_amplitude` (|x| > 500 uV),
`high_frequency` (median over channels of 30-45 Hz / 1-45 Hz power > 0.5), `line_noise` (mains share
>= 0.3). Deeply suppressed EEG (std about 0.5-3 uV) passes: suppressed windows are data.

**Background** of the whole window, absolute microvolt rules, unchanged: suppression = every
channel's peak-to-peak over 0.25 s under 10 uV for at least 0.5 s; classes suppressed (>= 0.9),
burst_suppression (>= 0.5 with >= 2 bursts), discontinuous (>= 0.1), continuous. Suppressed windows
are kept and flagged; excluding them is a sensitivity analysis.

**Time columns.** `days_from_arrest` and `clock_hour` (from the EDF header time of day; the date
is never read) are filled; `t_since_rosc_h` and `clock_bin` stay missing.

Output: `interim/windows/{pid}.parquet` with `schemas.window_columns(bands)`.

## Stage 3 as built (pipeline v2, 2026-11-24)

For every window of both scales and every band: re-reference as in Stage 2, rebuild the band's
sub-epoch grid (it must match the window table, otherwise Stage 3 stops and asks for a Stage 2
rerun), take the clean sub-epochs (decision `subepoch_count_rule`: `all_clean`, proposed, uses
every clean one, at least K; `fixed_k` uses exactly K, a seeded random subset), and compute:

- **dwPLI^2** from their tapered FFTs (`dwpli.subepoch_spectra` + `dwpli_from_spectra`), the
  171-edge vector of the window;
- **split halves** from the odd and the even used sub-epochs (for Stage 7's noise estimate; with
  50 % overlap the halves share some samples, so the noise estimate is slightly low);
- **surrogate null**, primary band and 60 s windows only (`connectivity.n_surrogates`, 10): each
  channel's sub-epoch sequence is circularly shifted by its own offset, slots spread so every
  channel pair is at least 2 sub-epochs apart (no shared samples at 50 % overlap); the 95th
  percentile of all surrogate edges pooled is the window's noise threshold, and
  `frac_edges_above_null` the share of real edges above it (about 0.05 for uncoupled noise).
  `null_gap_ok` records whether the spacing held (it cannot for delta at K = 29 with 19 channels,
  which is why the null runs on the primary band);
- **window benchmarks** from the same sub-epochs: `amplitude_uv`, `band_power_abs_{band}` (uV^2),
  `band_power_rel_{band}` (of 1-45 Hz), `mean_dwpli_{band}`, `n_used_{band}`.

Output `interim/connectivity/{pid}.npz`, rows aligned with the window table and NaN where a
window is unusable: `window_id`, `z_{band}`, `z_{band}_halves`, `usable_{band}`, `n_used_{band}` for
the primary scale (Stage 7 reads these) and the same with `_var` for the variability scale
(Stage 8). The window table is rewritten with the benchmark columns; rerunning is idempotent.
Cost about 30-60 ms per 60 s window.

## Stage 9 as built so far (pipeline v2, 2026-11-26)

One row per patient on exactly the windows Stage 7 used (`selected_window_id`); a patient Stage 7
excluded gets an `.excluded.json` marker instead. `benchmarks.stage.collect` stacks the rows into
the cohort table `processed/benchmarks.parquet` that Stage 11 reads. Columns are prefixed `nu_`
(nuisance covariates: adjust models, feed the pilot checks) or `bm_` (classical comparators).

Built: the nuisance covariates
- `nu_recorded_min`: recorded minutes of the windowed recordings (sidecar sample counts, EDF header
  duration as fallback);
- `nu_frac_unusable`: share of the 60 s windows not usable in the primary band;
- `nu_edge_noise_sd`: estimation noise of one edge in one selected window, from the Stage 3 split
  halves, sqrt(mean (half1 - half2)^2 / 4) (slightly low: the halves share samples);
- `nu_day`: mean days since arrest of the selected windows.

Built: graph comparators (`benchmarks/graph_measures.py`, numpy only), primary band, mean over the
selected windows, Brain Connectivity Toolbox conventions; weights = clip(dwPLI^2, 0, 1), pairs at
or below 0 have no edge:
- `bm_clustering`: weighted clustering coefficient (Onnela et al. 2005), weights normalised by the
  window's largest weight, mean over electrodes;
- `bm_log_path_length`: log of the characteristic path length, edge length 1/w, mean over pairs
  with a finite path (Floyd-Warshall), averaged over windows. Length 1 - w was rejected: it makes
  every shortest path the direct edge, so the path length would equal 1 - mean dwPLI^2 exactly.
  On the log scale (2026-11-26): path length scales as 1/coupling, so its raw values and their
  window-to-window SD grow mechanically as coupling weakens, and near-zero weights give a long
  right tail (66-196 across patients on the coupling-free npz test data). The log makes the
  coupling level an additive offset and its SD a relative, scale-free variability.

- `bm_efficiency`: global efficiency (Latora & Marchiori; BCT efficiency_wei), mean of 1 / shortest
  path length over ordered pairs, a pair without a path adding 0;
- `bm_mean_dwpli`: mean dwPLI^2 over the 171 edges as estimated (not clipped, since clipping the
  debiased estimator would push the mean up), equal to Stage 3's `mean_dwpli_{band}` averaged
  over the selected windows.

Built: quantitative EEG comparators, from the window table rows of the selected windows:
- `bm_amplitude`: Stage 3 `amplitude_uv` (median over channels of the SD over the used sub-epochs);
- `bm_suppression`: Stage 2 `suppression_fraction` (the complement of the background continuity
  index: under 10 uV for at least 0.5 s);
- `bm_rel_{band}`: Stage 3 relative band power (of 1-45 Hz), one column per band; a selected window
  unusable for a secondary band is skipped for that column only.

- `bm_spectral_entropy`: Stage 3 `spectral_entropy`, the normalized Shannon entropy of the 1-45 Hz
  Hann periodogram of the primary band's used sub-epochs, mean over channels (1 = flat spectrum).

Stage 9 refuses a window table without the Stage 3 benchmark columns (stale Stage 3 output) and
asks for a Stage 3 rerun.

**Stage 11 reads Stage 9 (2026-11-26).** `load_stats_data` rebuilds the cohort table from the patient
rows when they exist. `bm_` (and unprefixed) columns are the comparators. `nu_` columns enter only
when named in the decision `covariate_set`, which now proposes sex plus the four nuisance
covariates; unnamed ones are listed in `meta["nuisance_unused"]`. Patients without a Stage 9 row or
with a missing value are dropped and counted (`n_without_benchmarks`, `n_incomplete_benchmarks`).
Constant columns are already dropped by the models. Still to do outside Stage 9: the day 1-2
selection in Stage 0.

## Stage 8 as built (pipeline v2, 2026-11-26)

Window-to-window variability on the variability-scale windows (decision `variability_window_s`,
30 s proposed, 60 s alternative): analysis_minutes x 60 / variability_window_s usable windows per
patient, seeded; fewer gives an `.excluded.json`. Per window, on the full estimate and both split
halves, the area under the excess Betti-1 curve and the log characteristic path length (1/w). Per
readout: `sd_raw_` (SD across windows), `noise_var_` (mean (half1 - half2)^2 / 4) and `sd_`
= sqrt(max(sd_raw^2 - noise_var, 0)), the noise-corrected SD. Decision `analysis_minutes`
(8 or 16) replaces `n_windows_per_patient` in Stage 7 too, so both stages cover the same number
of usable minutes. Stage 11's secondary endpoint still expects the v1 recurrence columns.

## Stage 7 edge ranking (decision `edge_ranking`, 2026-11-26)

What the rank filtration ranks. `raw`: the dwPLI^2 values. `node_residual` (proposed): their
normal scores minus the best fit of a_i + a_j (one level per electrode), each against its own
random-order null passed through the same transform, so both nulls are exact for any noise
distribution (dwPLI^2 noise is skewed: residual skewness about 1, excess kurtosis about 2.4 on
coupling-free test windows). Reason: uneven electrode strength alone makes the raw-ranking Betti-1
excess negative, because graphs ordered by a_i + a_j are threshold-like and have almost no loops
(toy: -0.7 when electrode levels explain 20 % of edge variance, -2.3 when they dominate;
node_residual about 0 in both). Planted 4-electrode loops: bars above the null 0.16 per window
with node_residual vs 0.07 raw, and 0.31 vs 0.01 when electrode effects are added. Residuals of the
raw values (no normal scores) found more (0.41) but their Gaussian null is biased for skewed noise.
Stage 7 writes the chosen ranking unsuffixed and the other one's H1 readouts suffixed
`_rawrank` / `_noderes` (Betti-1 curve and excess, auc_excess_h1, max_pers_h1,
n_bars_above_null), plus `node_r2` (chance 0.106) and `node_sd` per window and patient, and
`edge_ranking`. Stage 8 uses the same ranking. Pilot gate: `python -m eegtda.pilot.electrode_strength
--config ... --subset pilot` writes results/pilot/electrode_strength.json (node_r2 against chance,
Spearman of node_sd with each ranking's excess, agreement of the two rankings).
