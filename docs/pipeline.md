# Pipeline map

> Stages renumbered 2026-11-26 into run order (docs/pipeline_v2.md has the old-to-new mapping);
> the v1 patient-cloud and recurrence stages are removed. The sections below describe each stage
> as built.

`eegtda stages` prints the live registry (`src/eegtda/pipeline.py`), grouped by phase. "Blind" =
runs inside the outcome guard. "Needs" = decisions that must be locked (or proposed, with
`--allow-proposed`).

| # | Stage | Entry module | Scope | Blind | Needs | Reads | Writes |
|--:|---|---|---|:-:|---|---|---|
| | **A. Secure side, outcome-blind, before the lock** | | | | | | |
| 0 | Cohort: analysis set, split, pilot, exclusion flow | `cohort.stage` | global | counts only | - | metadata.csv, JSON sidecars, EDF headers | `interim/cohort/{recordings,patients,outcomes,coverage,split,pilot}.parquet`, `results/cohort_flow.csv` |
| 1 | Signal harmonisation | `preprocessing.stage` | patient | yes | - | EDFs (analysed recordings only) | `interim/harmonized/{recording_id}.npy` (19 x T, float32 uV, 128 Hz) + `.json` |
| 2 | Windows (2 scales), sub-epoch QC, background | `windows.stage` | patient | yes | window_length_s, variability_window_s, reference, band, sub_epoch_design, clean_subepoch_fraction | harmonised EEG | `interim/windows/{pid}.parquet` |
| 3 | Connectivity per window and band | `connectivity.stage` | patient | yes | reference, band, sub_epoch_design, clean_subepoch_fraction, subepoch_count_rule | harmonised EEG, window table | `interim/connectivity/{pid}.npz` (z, halves, usable, n_used per band and scale; surrogate edge vectors for the primary band); window table + benchmark columns |
| 4 | Within-window graph topology | `topology.stage` | patient | yes | band, landscape_grid, landscape_n_levels, analysis_minutes, window_length_s, persistent_laplacian_pairs, edge_ranking, residual_terms | Stage 3 `z_{band}`, halves, usable, `surrogates_{band}` | `processed/topology/{pid}.npz` (or `.excluded.json`) |
| 5 | Window-to-window variability | `temporal.stage` | patient | yes | band, variability_window_s, analysis_minutes, landscape_grid, landscape_n_levels, edge_ranking, residual_terms | Stage 3 `_var` arrays, window table | `processed/temporal/{pid}.parquet` (or `.excluded.json`) |
| 6 | Benchmarks and nuisance covariates | `benchmarks.stage` | patient | yes | band | Stage 4 selected windows, Stage 2/3 window table and arrays, Stage 0 recordings | `processed/benchmarks/{pid}.parquet` (or `.excluded.json`) |
| 7 | Pilot diagnostics (so far: electrode-strength gate) | `pilot.stage:run_diagnostics` | global (pilot patients) | yes | - | Stage 4 topology files | `results/pilot/` (aggregates only) |
| | **B. Outside (your machine)** | | | | | | |
| 8 | Validation (simulations at measured pilot levels) | `validation.stage` | global | yes | - | exported pilot aggregates | `results/validation/` |
| | **C. Secure side, outcome-linked, after the lock** | | | | | | |
| 9 | Statistics (group curves, incremental value, held-out classification) | `stats.stage:run_discovery` / `run_confirmation` | global | no | outcome_coding, covariate_set, h0_h1_weighting, landscape_n_components, topology_null, topology_aggregation, primary_readout (+ all, for confirmation) | topology + benchmarks + temporal tables, outcomes | `results/stats/{discovery,confirmation}/` (see docs/statistics.md) |
| 10 | Interpretation (quantitative; Mapper deferred) | `interpretation.stage` | global | no | - | all | `results/interpretation/` |

## The study run (2026-12-23)

`python -m eegtda.study` runs everything in a fixed order (`src/eegtda/study.py`):

| Step | What happens | Rule |
| --- | --- | --- |
| Preflight | packages, settings, files | stops if something is missing |
| Stage 0 | cohort, pilot of 150, all others = main group | single bad rows or files are left out and counted; stops above 5 % |
| Stages 1-2 | clean signal, usable minutes | |
| Length | minutes per patient, chosen and locked | the longest that keeps 95 % of the patients who have 8 |
| Stages 3-4 | networks, signal clouds, loops | failures are caught per patient and counted |
| Milestone 1 | pilot, main group, everyone | reliable >= 0.5, unique >= 0.25; coupling also measurable and calibrated |
| Decision | which measures go on | pass every gate in the main group, not contradicted by the pilot |
| CPC test | `--cpc`, once | trend and added value, Holm over all tests |
| Data report | `data_use.txt`: every file and patient, used or left out and why (`cohort/data_use.py`) | the lines add up to the total |
| Export | `results/export/study/` | masked and checked |

`unique` needs at least 200 patients: in simulations a measure fully explained by 33 ordinary measures
still passed in about 57 % of runs with 100 patients, 35 % with 200, 25 % with 300 and 7 % with 400 (61
measures: 50, 5, 0 and 0 %). The prediction is made from the ordinary measures and from their ranks, and
the better one counts: before that (2026-12-23), outliers in the ordinary measures let every redundant
measure pass. The pilot is therefore only asked for the other gates. If
the main group is below 200, everyone together is judged instead; below that nothing can pass.

All patients are used in the CPC test: which measures are tested is decided without outcomes, so there
is nothing left for a discovery/confirmation split to protect. Every other topological measure, passed
or not, is reported beside it as an effect size with an interval and no p-value. If nothing passes, nothing is tested.

## Milestone 1 (outcome-blind, Aim 1; version 3, 2026-12-22)

**Study question:** do topological measures of EEG after cardiac arrest give reliable information that
ordinary EEG measures do not? Two parts, each with its own verdict:

1. **Coupling:** loops of the network between the 19 electrodes (one dot = one electrode).
2. **Signal:** loops of the signal over time, one electrode at a time (one dot = one moment; delay
   embedding), minus matched linear surrogates, averaged over the 19 electrodes (since 2026-12-24).

Same patients, same minutes, same limits for reliability and uniqueness. One part never rescues the
other, there is no combined score, and the parts are not ranked against each other. The coupling
measures are a summary of the linear coupling, not evidence of nonlinear dynamics. A signal measure that
differs from its surrogates means "not a stationary linear signal": bursts, discharges and artifacts count too.

The coupling part does not try to detect cortical rings: through volume conduction
one lagged source pair makes a chordless 4-electrode loop, and in head-model simulations ring-free
coupling was flagged as often as rings. Stages 5-10 belong to the older design. The npz test data only check that the program runs; no result on them counts.

To run single steps instead of the study command: `eegtda run 0`, `eegtda run 1|2|3|4 --allow-proposed --jobs N`,
`python -m eegtda.milestone1 --subset pilot|replication|all`, all with `--config CFG`.

| Part | As built |
| --- | --- |
| Windows | `connectivity/pooled.choose_windows`: the `analysis_minutes` usable 60 s windows closest together inside one recording, on the earliest day that has a recording with enough. Several recordings or days only as a fallback, flagged |
| Patient network | Stage 3: one debiased wPLI^2 from all their used sub-epochs, 4-13 Hz plus theta [4, 8) and alpha [8, 13) |
| Null | Balanced shared-sign block surrogates (`connectivity.pooled_block` sub-epochs per block, exactly half the blocks flipped, 100 surrogates) |
| Halves | First and second half of the windows, each balanced on its own |
| Candidates | Stage 4, `topology/m1.py`, on residuals after electrode and distance terms. Edges are added one at a time, strongest first, up to the complete network, and each measure uses that whole filtration: `longest_avg` (longest loop, log(death/birth)), `total_avg` (total persistence = area under the Betti-1 curve over all densities), `entropy_avg` (persistent entropy). Each averaged over 20 copies of the network shifted by its own edge noise; excess over the surrogates' median. Judged separately |
| Reported only | `count_avg` (loops open at 5, 10, 15, 20 and 25 % density, judged until 2026-12-24), `landscape_avg` (area of the persistence landscape), `maxlog` (no averaging), `loop_nodes`, Betti-0, and the Betti-1 curve per CPC group |
| Gates | `milestone1.py`, `configs/m1_rules.yaml`: measurable, calibrated, reliable, unique (comparators from the other half; only judged for a reliable readout). The planted-ring gate was removed |
| Comparators | 33, fixed before the real pilot. Network: mean dwPLI^2, triangles, 4-cliques, Betti-0, clustering, modularity, efficiency, Fiedler value, weight and strength statistics, pair count and pair dominance. Signal (`benchmarks/signal_measures.py`): amplitude, band powers, slope, entropies, kurtosis, skewness, variability and autocorrelation of band power, sharpness. Nuisance: suppression, recorded minutes, window span. The coupling part is compared with 31 of them, without triangles and 4-cliques (2026-12-24): those are building blocks of the loops (Euler identity), not ordinary EEG measures. Uniqueness beyond them too is reported (`unique_beyond_cliques`). In made-up networks total persistence was 0.66 unique without them and 0.39 with (`scripts/checks/ordinary_list_check.py`) |
| Also reported | theta against alpha; patients left at 6-20 usable minutes; `profile`: aggregates for realistic simulations |
| Signal part | `topology/one_electrode.py`, settings in `delay:` (not to be tuned): 5 s segments of the same minutes, only if every sub-epoch touching them is clean, 20 per half evenly spread; one cloud per electrode, 7 coordinates, delay at the first zero of that electrode's autocorrelation, 150 points; full Vietoris-Rips filtration (ripser), H1 bars in units of the median distance. The same for 2 linear surrogates of each segment (IAAFT of that electrode alone, after end matching of data and surrogate; without it, linear signals with much slow activity differed from their surrogates, `scripts/checks/surrogate_check.py`). Judged separately, data minus surrogates, mean of 19 electrodes: `total` (total persistence = area under the Betti-1 curve), `number` (of loops), `entropy` (persistent entropy). Reported: `longest`, `landscape`, the three without subtraction (`_raw`), and all 19 electrodes in one cloud (`all19_`, `topology/delay.py`, judged until 2026-12-24) |
| Signal gates | Each judged measure: reliable and unique, where unique is the lowest value against three lists: the 33 comparators, 28 ordinary measures of how the electrodes differ and relate (`SPATIAL_MEASURES`), and both |
| Why one electrode | Published EEG studies with delays and several electrodes use one cloud per electrode (4 of 4 peer-reviewed); no precedent was found for 19 electrodes x 7 delays (`docs/literature/`). In simulations (`scripts/checks/`) no design finds clearly more, no raw measure is unique in any design (at most 0.06), and no raw measure should be judged. The earlier reason for all 19 rested on the one-level count, which was dropped |
| Unique, both parts | Since 2026-12-23 the best of four predictions counts: straight-line from the values, straight-line from the ranks, trees, and squares and products of the first 8 components. Simulation, 300 patients: a U-shaped function of what the ordinary measures share fell from 0.70 to 0.24 "unique"; a measure with 40 % of its own stayed at 0.48 |
| CPC report | `cpc_test.py`: every topological measure with median and quartiles per CPC group, SD per group step and its AUROC alone for CPC 3-5, all with intervals; the ordinary measures together for comparison. p-values only for measures that passed. Betti-0 of the network stays among the ordinary measures, because it is the length of the minimum spanning tree; it is reported here too. Plus one classification comparison per part (`classify.py`): support vector machine, CPC 3-5 against 1-2, ordinary measures alone against ordinary measures and all topology of the part (Betti-1 curve, landscapes, persistence image, single numbers, each minus surrogates); nested cross-validation, gain in AUROC with a patient-bootstrap interval; reported only |
| Speed | `topology.legacy_candidates: false` skips the 60 window-level candidates and, in Stage 3, every window outside the chosen minutes, the delta band and the per-window benchmarks (2026-12-23; the stored `pn_`/`dl_` arrays are bit-identical, and Stage 2's table is no longer rewritten); `connectivity.n_surrogates: 0` the per-window surrogates. Stage 4 takes about 45 s per patient for the coupling part, 35 s for one electrode at a time and 20 s for all 19 in one cloud (one job); with `--new-version`, parts made by the same version of their calculation with the same settings are kept |
| Robustness | Per-patient failures are caught and counted by type (`results/failures/stageN.json`) |
| Switched off | Stages 5-10, the 16-minute AMBER amendment, the 60 Hz notch |

Calibration of the balanced surrogate: `scripts/m1_calibration_sim.py`.

## Implementation status

- [x] 0. Cohort: ingestion, channel mapping, analysis set (days, layout, duplicates), split, pilot, flow table
- [x] 1. EDF reader, resampling, harmonisation
- [x] 2. Windows, sub-epoch QC, background (three channel rules for suppression, amplitude)
- [x] 3. dwPLI^2, window benchmarks, block sign-flip surrogate null (edge vectors stored for Stage 4), split halves
- [x] 4. Within-window topology (all candidate readouts: 5 rankings x 2 nulls x 2 aggregations x 3 readouts; electrode diagnostics)
- [x] 5. Window-to-window variability (log path length)
- [x] 6. Nuisance covariates and benchmarks
- [x] 7. Pilot diagnostics (10 tests), pre-registered decision rules (configs/pilot_rules.yaml, pilot/decide.py), masked export (pilot/export.py), core pilot plots (plots/pilot.py); tests 5-6 (descriptive) not built
- [x] 8. Validation outside: simulated cohorts matched to the pilot export through the real Stage 9 code; error rates, power, residual confounding, pre-registered setting rules; chain check on development windows
- [x] 9. Statistics v2: trend test across CPC 1-2 / 3 / 4-5 (Freedman-Lane), incremental value over classical measures + clique counts (proportional odds, out-of-fold AUROC, calibration), curve test, sensitivities, plot data, masked export, one-shot confirmation; v1 code removed
- [~] 10. Interpretation: driver description and windows of interest done; Mapper deferred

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
the pilot and the Stage 9 layout strata use analysed recordings only. A split made before this
rule is refused (eligibility differs); delete split.parquet and pilot.parquet and rerun Stage 0 if
no outcome-linked analysis has used it yet. `results/cohort_flow.csv`: patients and recordings at
each step by CPC group (1-2 / 3 / 4-5 / missing), cells 1-4 shown as "<5" (and one more cell
starred if only one is hidden in a row); rerun Stage 0 after Stage 4 to add the "enough usable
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
than a window is dropped. `scale = "primary"` uses `window_length_s` (proposed 60 s, Stages 4 and 6);
`scale = "variability"` uses `variability_window_s` (proposed 30 s, Stage 5). Both scales are in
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
- **split halves** from the first and the second half of the used sub-epochs in time, sharing no
  samples (`dwpli.split_halves`; since 2026-12-14, before that odd/even, whose noise correlates for
  rhythmic signals under 50 % overlap). Used for reliability and noise estimates downstream; the
  (h1 - h2)^2 / 4 noise estimate is approximate (too large for weak edges, too small for topology
  readouts: project note on the independent critique);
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
the primary scale (Stage 4 reads these) and the same with `_var` for the variability scale
(Stage 5). The window table is rewritten with the benchmark columns; rerunning is idempotent.
Cost about 30-60 ms per 60 s window.

## Stage 6 as built so far (pipeline v2, 2026-11-26)

One row per patient on exactly the windows Stage 4 used (`selected_window_id`); a patient Stage 4
excluded gets an `.excluded.json` marker instead. `benchmarks.stage.collect` stacks the rows into
the cohort table `processed/benchmarks.parquet` that Stage 9 reads. Columns are prefixed `nu_`
(nuisance covariates: adjust models, feed the pilot checks) or `bm_` (classical comparators).

Built: the nuisance covariates
- `nu_recorded_min`: recorded minutes of the windowed recordings (sidecar sample counts, EDF header
  duration as fallback);
- `nu_frac_unusable`: share of the 60 s windows not usable in the primary band;
- `nu_edge_noise_sd`: estimation noise of one edge in one selected window, from the Stage 3 split
  halves, sqrt(mean (half1 - half2)^2 / 4) (approximate; moves little with signal quality);
- `nu_edge_reliability` (2026-12-14): edge-profile reliability of the patient-mean edge vector,
  Spearman-Brown corrected correlation over the 171 edges between the two halves' means
  (`topology/matching.py`); tracks signal quality and how structured the coupling is;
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

Stage 6 refuses a window table without the Stage 3 benchmark columns (stale Stage 3 output) and
asks for a Stage 3 rerun.

**Stage 9 reads Stage 6 (2026-11-26).** `load_stats_data` rebuilds the cohort table from the patient
rows when they exist. `bm_` (and unprefixed) columns are the comparators. `nu_` columns enter only
when named in the decision `covariate_set`, which now proposes sex plus the four nuisance
covariates; unnamed ones are listed in `meta["nuisance_unused"]`. Patients without a Stage 6 row or
with a missing value are dropped and counted (`n_without_benchmarks`, `n_incomplete_benchmarks`).
Constant columns are already dropped by the models. Still to do outside Stage 6: the day 1-2
selection in Stage 0.

## Stage 5 as built (pipeline v2, 2026-11-26)

Window-to-window variability on the variability-scale windows (decision `variability_window_s`,
30 s proposed, 60 s alternative): analysis_minutes x 60 / variability_window_s usable windows per
patient, seeded; fewer gives an `.excluded.json`. Per window, on the full estimate and both split
halves, the area under the excess Betti-1 curve and the log characteristic path length (1/w). Per
readout: `sd_raw_` (SD across windows), `noise_var_` (mean (half1 - half2)^2 / 4) and `sd_`
= sqrt(max(sd_raw^2 - noise_var, 0)), the noise-corrected SD. Decision `analysis_minutes`
(8 or 16) replaces `n_windows_per_patient` in Stage 4 too, so both stages cover the same number
of usable minutes. Stage 9's secondary endpoint still expects the v1 recurrence columns.

## Stage 4 edge ranking (decision `edge_ranking`, 2026-11-26)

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
Stage 4 writes the decided ranking unsuffixed (Stage 5 uses the same), plus `node_r2` (chance
0.106) and `node_sd` per window and patient, `edge_ranking` and `residual_terms`. Pilot gate:
`python -m eegtda.pilot.electrode_strength --config ... --subset pilot` writes
results/pilot/electrode_strength.json (node_r2 against chance, Spearman of node_sd with the
raw, node_residual and residual_perm excess, agreement of the rankings).

## Stage 4 candidate readouts (2026-11-27)

The pilot chooses the primary readout by decisions only, without rerunning, so Stage 4 computes
every candidate for the primary band (`topology/candidates.py`, keys
`cand_{ranking}_{null}_{agg}_{readout}`):

| Part | Options | Decision |
|---|---|---|
| ranking | `raw`; `noderes` (normal scores minus a_i + a_j, fixed null); `residperm` (raw values minus a_i + a_j, each vector's own shuffle null); `_dist` variants add distance-quartile terms from approximate 10-20 scalp positions | `edge_ranking`, `residual_terms` |
| null | `own` (random-order null, or the shuffle null for residperm); `surr` (the patient's Stage 3 surrogates through the same ranking: matched to the recording's noise, coupling destroyed) | `topology_null` |
| aggregation | `win` (mean of per-window readouts); `static` (readout of the patient-mean edge vector, about sqrt(n_windows) less noise) | `topology_aggregation` |
| readout | `auc` (excess Betti-1 area); `maxpers` (longest H1 bar); `bars` (H1 bars above the null's 95th percentile of the longest bar) | `primary_readout` |

Also stored: the excess curve of each combination, per-window values (`_windows`, reliability) and
static readouts of the odd/even half means (`_h1`/`_h2`, split-half reliability);
`cand_has_surrogates`. `candidates.primary_key(decisions)` gives the key Stage 9 uses. Stage 3 now
stores `surrogates_{band}` (primary windows x n_surrogates x 171, float32, NaN where unusable);
Stage 4 refuses older Stage 3 files. Settings: `topology.perm_null_orders` (100 shuffles per
vector) and `topology.static_surrogate_draws` (200).

The residperm shuffle null permutes the residuals, not the raw values: with skewed noise plus
electrode levels, 6.5-8 % of windows had a bar above the null (100 shuffles), against 10-13 % when
the raw values were shuffled. Toy checks (tests/test_topology_candidates.py): the distance term
removes a distance gradient (correlation -0.76 to -0.12); a planted chordless 4-loop at 6 SD gets
a bar in 57-72 % of windows with residperm against 5-7 % raw; with electrode levels the raw/own
excess is about -2.3 while raw/surr stays near 0. On the npz test data (no real coupling) every
candidate except raw/own was near 0. Cost about 6 s per patient (8 windows, 10 surrogates).

## Stage 2 channel rule and Stage 3 surrogates (2026-11-28)

**Suppression channel rule** (decision `background_channel_rule`, proposed `75pct`). The original
rule called a moment suppressed only if every channel was below 10 uV. With ECG on a few
electrodes at a heart rate of ~110/min an isoelectric EEG then comes out continuous, because every
stretch is shorter than the 0.5 s minimum (simulated; tests/test_stage2.py). On the first 75 real
recordings (47 patients, counts only, `scripts/suppression_counts.py`) it found no suppressed
patient although 1-4 had a median-channel RMS below 2.5 uV and 8 below 5 uV. Stage 2 now stores
the class and suppressed share under all three rules (`all`, `75pct` = at least 15 of 19 channels,
`median`) plus `amplitude_rms_uv` (median-channel RMS); the unsuffixed columns follow the decision.
Stage 7 `background_rule` checks which rule calls the suppression-amplitude windows (< 2.5 uV RMS)
suppressed and leaves the active ones (>= 10 uV) continuous.

**Surrogates** (config `connectivity.surrogate_method`, default `signflip`). The first
construction shifted each channel's sub-epochs by whole sub-epochs. A shared rhythm that keeps its
phase (a stable oscillation, ECG, periodic discharges) then gets a consistent non-zero lag in the
surrogate, i.e. the surrogates contain coupling the data lack: with no lagged coupling, 47 %
(stable rhythm) and 100 % (periodic discharges) of data edges fell below the surrogates' 5th
percentile, and 49 % on the npz test data (the cause of the earlier "0.4 % of edges above the
null"). The replacement flips the sign of each pair's imaginary cross-spectrum at random per block
of 4 sub-epochs (2 x the overlap span; independent flips per sub-epoch make the null too narrow
because overlapping sub-epochs are correlated): 4.8-6.2 % in both tails for noise, a stable
rhythm and periodic discharges, the same power for real lagged coupling. On the npz data the
lower-tail share fell to 6.0 % and the share of edges above the null rose to 5.8 % (no coupling,
as expected). Details and numbers: connectivity/surrogate_null.py.

## Stage 7 pilot diagnostics (2026-11-28)

`eegtda run 7` runs every test on the pilot patients, outcome-blind, and writes one JSON per test
plus `pilot_report.json` to results/pilot/ (aggregates; NaN as null; no identifiers):

| File | Test | Feeds |
|---|---|---|
| electrode_strength | electrode-level fit vs chance; electrode spread vs raw excess | `edge_ranking` |
| background_rule | amplitude band x class per channel rule | `background_channel_rule` |
| signal_above_noise | share of edges above the surrogate threshold per patient, by amplitude band and class (tests 1-2) | measurability, Aim 2 population |
| signal_vs_surrogates | per patient: share of data edges above the surrogates' 95th percentile minus the share below their 5th; coupled share vs the mirror share (no-coupling reference) | signal gate (RED) |
| geometry | distance terms' R^2 beyond the electrode fit vs chance 0.020; coupling vs distance (test 4) | `residual_terms` |
| reliability | split-half Spearman-Brown per candidate, and after regressing on the noise level, minutes and residual skewness (test 7) | `topology_aggregation`, `primary_readout` |
| redundancy | unique reliable variance = reliability - R^2_cv from the classical set, clique counts (triangles, 4-cliques, Betti-0 area) and regional coupling (tests 8/8b) | `primary_readout` |
| loop_presence | share of windows / patients with a bar above the null (test 9, data side) | `primary_readout` |
| null_calibration | own nulls with surrogates as data (false-positive rate, excess); surrogates' lower tail (test 10) | `topology_null` |
| planted_loops | a chordless 4-electrode ring planted in real windows at 1-6 x the window's noise SD: detection by each candidate vs unplanted (test 11) | `primary_readout` (bars) |
| excess_curves | mean excess Betti-1 curve per candidate over the pilot patients (mean, SE, n per grid point); null_calibration has the same curve for surrogates fed in as data | plots only |

The surrogate null cannot be calibrated against surrogates (they are exchangeable with each other),
so its check is the lower tail: coupling only raises the debiased dwPLI^2, so more than 5 % of data
edges below the surrogates' 5th percentile means the surrogates are narrower than the noise.
Split-half reliability alone passes pure noise whose level differs between patients; the
noise-adjusted value does not (tests/test_pilot_tests.py). On the npz data Stage 7 takes ~40 s for
4 pilot patients (the calibration ~8 s per patient). Settings: config `pilot_tests`.

## Stage 7 decision rules and export (2026-11-28)

`configs/pilot_rules.yaml` is the pre-registration: fix and commit it before Stage 7 runs on real
pilot data. At the end of Stage 7, `pilot/decide.py` applies it (also `python -m
eegtda.pilot.decide --config ...`) and writes `results/pilot/proposed_locks.yaml` (value, basis,
rationale and the `eegtda decisions lock` command per decision) and `decide_trace.json` (every
candidate and the first gate it failed), both with the SHA-256 of the rules and of the report.
Nothing is locked automatically.

Gate order: ranking (electrode structure excludes raw; geometry decides the distance term) ->
calibration (own null within Bradley's 2.5-7.5 %, area bias <= 0.2 between-patient SD; surrogate
null only if the own null fails and the lower tail is <= 7.5 %) -> reliability (>= 0.5, noise-
adjusted >= 0.4) -> uniqueness (>= 0.10) -> for bars: loops at >= 2 x the calibrated false rate
(binomial p < 0.05) and >= 80 % detection of a ring planted at 4 x the noise SD -> preference
(bars, then area, then longest bar; within a readout the most unique). The order matters: on the
npz data the raw ranking was the most reliable readout (0.87) because it measures electrode strength.

Verdict: RED = no measurable coupling (excess share < 0.10, with >= 20 patients) or nothing
reliable after the amendment; AMBER = measurable but no candidate passes: the one pre-registered
amendment (analysis_minutes 16), used once; GREEN = a candidate passes every gate.

The chance reference for "measurable" is the data's own lower tail, not surrogates against
surrogates: sign-flip surrogate edges are independent across pairs while data edges in a window
share noise, so surrogate pseudo-patients understate the spread (on 4 npz patients: 75 % of
patients "coupled" vs 0 % of surrogates, at a null-like pooled rate of 5.8 %).

`python -m eegtda.pilot.export --config ...` writes `results/export/pilot/` (pilot_report.json,
proposed_locks.yaml, decide_trace.json, MANIFEST.txt with SHA-256): counts 1-4 become "<5", a rate
or summary resting on fewer than 5 cases loses its numbers, small counts in rationales are masked,
and nothing is written if a patient or recording ID, a file name, a date or a clock time appears.
Only this folder leaves the secure side. Stage 7 takes about 8 s per patient for the calibration
and 8 s for the planted loops on the npz data (about 25 min for 95 pilot patients).

## Core plots (2026-11-28)

`python -m eegtda.plots pilot <export folder>` and `python -m eegtda.plots stats <plot_data.json>`
draw PNG and PDF from the aggregate files only, so they run outside on the masked export (they work
on `results/pilot/` too). Patient-level plots are not made. Masked or missing values are left out and
named in the subtitle, never drawn as zero; a plot whose data are absent is listed as skipped.

| Plot | From | Shows |
|---|---|---|
| candidate_map | decide_trace | noise-adjusted reliability vs unique reliable variance per candidate, one panel per readout, gate region shaded; the chosen candidate (or the one furthest through the gates) ringed; only the decided residual-terms variant |
| null_calibration | null_calibration | own-null false-positive rate on surrogates-as-data with Wilson CI and Bradley's 2.5-7.5 % band; the surrogate lower-tail check in the subtitle |
| planted_rings | planted_loops | detection of a planted 4-electrode ring against its strength (0 = unplanted), per window and patient mean, gate at 80 % / 4 SD |
| loop_presence | loop_presence + trace | share with a bar above the null vs the calibrated false rate and the 2x gate; candidates stopped at an earlier gate are faded |
| excess_curves | excess_curves + null_calibration | mean excess Betti-1 curve with 95 % band per ranking, against the surrogates-as-data curve |
| readout_by_group | plot_data | the chosen readout per CPC group (box from 5/25/50/75/95th percentiles, mean), primary test in the subtitle |
| excess_curve_by_group | plot_data | group mean curves with bands; trend per density with simultaneous band, significant densities shaded |
| roc_calibration | plot_data | out-of-fold ROC and calibration of M0 (covariates + classical + clique counts) vs M1 (+ topology) |
| forest | plot_data | primary effect and AUROC gain with CI for the primary and every sensitivity analysis |
| signal_quality | plot_data | readout mean per quintile of edge-profile reliability and of amplitude, with each quintile's outcome-group mix (2026-12-14) |

`stats/plot_data.py` is the contract Stage 9 v2 must write (`results/stats/{discovery|confirmation}/
plot_data.json`, aggregates, masked like the pilot export); `problems()` lists shape errors.
Colours: ranking families fixed per entity (raw blue, node residual orange, residual shuffle aqua;
"+ distance" dashed or hollow), outcome groups one blue ramp light to dark, comparators grey; the
palette passes the colour-blind checks for these uses. The excess curves need a Stage 7 run with
this version (`excess_curves` is new); older exports draw the other four pilot plots.

The export now also nulls lists of numbers (curves, CIs) in a part resting on fewer than 5 cases,
and leaves design constants (ring size, rules version) unmasked.

## Stage 9 v2 (2026-11-28)

`eegtda run 9` (discovery) and `eegtda confirm` (once) read the Stage 0 tables, the Stage 3 edge
vectors of the selected windows, the Stage 4 primary candidate (`candidates.primary_key`), Stage 5
and Stage 6, and write `results/stats/<subset>/results.json` and `plot_data.json` (aggregates only).
`python -m eegtda.stats.export --subset <subset>` writes the masked copy to
`results/export/stats/<subset>/`; `python -m eegtda.plots stats <plot_data.json>` draws the plots.

| Step | What | Module |
|---|---|---|
| Patient table | readout, its two sibling readouts and excess curve; covariates (`covariate_set`); comparators = every bm_ column + three clique-count summaries of the same ranked edge vector (mean triangles and 4-cliques over the redundancy densities, Betti-0 area); strata (sex x layout, small strata pooled); every drop counted | stats/data.py |
| Population | decision `analysis_population`: non_suppressed = bm_suppression < `stats.suppression_max` (0.5) | stats/report.py |
| Outcome | decision `outcome_coding`: grouped_3 = CPC 1-2 / 3 / 4-5 -> 0 / 1 / 2 | stats/outcome.py |
| Primary test | readout ~ group + covariates; t of the group slope; Freedman-Lane permutation within strata, two-sided; effect in SD units per group step with a bootstrap CI | stats/association.py |
| Incremental value | proportional odds M0 (covariates + comparators, or their frozen PCA: `comparator_reduction`) vs M1 (+ readout): LR test (asymptotic or permutation, `stats.lr_method`), odds ratio per SD; out-of-fold P(CPC 3-5) by repeated stratified K-fold: AUROC of both, gain with bootstrap CI, ROC, calibration | stats/incremental.py, stats/ordinal.py |
| Family | decision `aim2_mode`: confirmatory = Holm over the two p-values; descriptive = the same numbers, exploratory, no claim (proposed by Stage 7 from the verdict) | stats/report.py |
| Curve | trend per edge density of the excess Betti-1 curve, max-t family-wise threshold, simultaneous band; group mean curves with bootstrap bands | stats/association.py |
| Secondary | the candidate's other two readouts; Stage 5 variability (exploratory) | stats/report.py |
| Sensitivities | other population; CPC 1-2 vs 4-5 and 1-2 vs 3 only if both groups have >= `stats.min_group_n_contrast` (30); sedation proxy nu_beta_rel (13-30 Hz relative power, Stage 3/6) as covariate; day 1 and day 2 patients; reliability capped at decision `matching_reliability_target` (noise added to patients above it, nobody excluded; topology/matching.py); permutation strata x reliability tertiles; `stats.alternative_runs` (e.g. a Laplacian-reference or 16-minute Stages 1-4 run); non-neurological CPC 5 listed as not available | stats/report.py |
| Signal quality (2026-12-14) | M0 of the incremental model also holds `stats.snr_adjusters` (nu_edge_reliability, bm_amplitude) as restricted cubic splines (`stats.spline_knots` 4; bm_amplitude's linear term is already a comparator); `signal_quality`: readout and group mix per quintile of each; `population_loss`: patients inside and outside the population and the selected windows' suppression share, per group | stats/data.py, stats/splines.py, stats/report.py |

The proportional-odds model is our own (numpy/scipy), checked against statsmodels to 1e-3, because
the permutation LR and the cross-validation refit it hundreds of times. Known answers
(tests/test_stats_v2.py, synthetic cohorts in tests/stats_cohort.py): a null cohort gives no effect;
a planted unique effect is found and credited as incremental; an effect that runs through
bm_clustering is found by the primary test but not credited as incremental; the trend test rejects
at about 5 % under the null; confirmation refuses unlocked decisions and runs once.

The export now nulls every number inside a part resting on fewer than 5 patients (nested parts
too) and leaves design constants (df, folds, repeats) unmasked. Removed with the rewrite: the v1
landscape analysis (stats/analysis, primary, frozen, classification, sensitivity, secondary,
models, inputs, curves, figures), topology/persistence.py, and the decisions use_pca,
pca_n_components, h0_h1_weighting, landscape_n_components.

## Stage 8 v2: validation outside (2026-11-30)

`python -m eegtda.validation run <pilot export> --config <config> --jobs 4` (or `eegtda run 8` on
`<results>/export/pilot`) needs only the masked export; no outcome is used, only group sizes. It
writes `results/validation/report.json`, `recommendations.yaml` (text to bring in before locking)
and two plots. Rules: `configs/validation_rules.yaml`, written before the real export is seen.

What Stage 7 now exports for it (`stage8_inputs` in pilot_report.json, `cohort_groups.json`):
per candidate the readout's mean, SD, share of zeros and quantiles (2.5 %-97.5 %, no extremes) and
its correlations with the block (clique counts, bm_ measures, nu_ covariates); per ranking x
aggregation the block's correlation matrix and split-half reliabilities (clique counts and graph
measures; null for spectral measures and covariates); the shares of non-suppressed patients and of
patients with >= 8 / >= 16 usable minutes; CPC 1-2 / 3 / 4-5 counts per subset (masked).

| Part | What | Module |
|---|---|---|
| Specification | the candidate Stage 9 will test (chosen, else the configured decisions, or --key); group sizes of the confirmation half x the non-suppressed share; refuses masked numbers it needs | validation/spec.py |
| Simulator | block ~ N(0, pilot correlations); readout = block part + stable unique part u + noise (1 - reliability); mapped to the pilot marginal (rounded if a count); groups cut from an ordinal latent to the exact sizes; the Stage 9 signal-quality adjusters (stats.snr_adjusters) enter the incremental M0 as the same restricted cubic splines (nu_edge_reliability carried in the Stage 8 block for this) | validation/simulate.py |
| Scenarios | null; nuisance (outcome via nu_ covariates); classical (via the comparator most correlated with the readout); latent (via the TRUE value of that comparator, measured at its split-half reliability: residual confounding); unique (via u, at several sizes) | validation/simulate.py |
| Experiments | the real `stats.report.run_pair` on every cohort; Wilson CIs; power curve and smallest detectable effect | validation/experiments.py |
| Rules | stats.lr_method (permutation only if the asymptotic LR leaves 2.5-7.5 % and permutation fixes it; then the nuisance and classical incremental checks are re-run with it, the asymptotic checks kept as checks_asymptotic_lr); comparator_reduction (pca90 only if the full block is miscalibrated and pca90 is not); analysis_minutes (16 if it gains >= 10 power points; Spearman-Brown reliability, fewer patients); stats.n_permutations (MC SE <= 0.002 at p = 0.025); incremental_interpretation (a reporting rule, below); which binary contrasts pass the 30-patient rule | validation/experiments.py |
| Chain check | development data only: plant chordless rings or 4-cliques in real Stage 3 windows in a share of patients that rises with the outcome group, recompute readout (against the candidate's own null kind: the patient's unplanted surrogates for a surrogate candidate), clique counts and graph measures, run Stage 9. Rings are "inconclusive" when Stage 7's planted test says the candidate does not see a ring (detection below pilot_rules sensitivity.min_detection); `--key` runs it for another candidate | validation/chain.py |

Residual confounding, found with the chain check: when 4-cliques (clustering, no loop) were
planted, the incremental test credited the readout in 3 of 20 independent synthetic cohorts (15 %,
expected 5 %). A comparator measured with error leaves part of its construct unadjusted, and a
readout that is a second measure of the same construct then "adds information" (Westfall and
Yarkoni 2016). The latent scenario measures it: with the comparator at reliability 0.5 / 0.8 / 0.98
the incremental test rejected 42 % / 10 % / 5.5 % in simulation. Stage 8 runs it at the pilot's
measured reliability; if the rate exceeds 7.5 %, a significant incremental result is reported as
"adds information to the measured comparators", not as "beyond the classical construct".

Measured on synthetic specifications (250 patients, reliability 0.5): null 3-4 %, nuisance about
4 %, classical primary 48 % / incremental 6 %, unique effect 0.5 about 60 % power; 0.13 s per
simulated cohort (defaults: about 10 minutes with --jobs 4). Removed: the v1 cloud tools
(validation/gaussian_null, simulation, surrogates and their test).

## Changes after the independent critique (2026-12-14)

Decisions and simulation evidence: project note `eeg-tda-cpc_critique_response_2026-12-04.md`.

| Change | Where |
|---|---|
| Split halves are the first and second half of the used sub-epochs (no shared samples), not odd/even | connectivity/dwpli.py `split_halves`, connectivity/stage.py |
| Surrogates: per-pair signs for the edge-level QC threshold; one shared sign per block for all pairs (block time reversal) for the stored surrogate edge vectors, i.e. the surrogate topology null; blocks of `connectivity.surrogate_block_s` (12 s = 12 sub-epochs at 2 s / 50 %); `n_surrogates` 40 | connectivity/surrogate_null.py |
| Decision `topology_null` proposed `surrogate`; pilot rule `calibration.primary_null: surrogate` (own-null candidates are not chosen; the surrogate null needs only the lower-tail check); the planted-ring test also runs against the surrogate null | configs/decisions.yaml, configs/pilot_rules.yaml (version 2), pilot/decide.py, pilot/planted.py |
| `nu_edge_reliability` (Stage 6) and the pilot's `signal_quality` report (reliability quantiles; each candidate's Spearman with reliability and amplitude); decision `matching_reliability_target` proposed from the pilot's 25th percentile among non-suppressed patients | benchmarks/patient_level.py, pilot/reliability.py, pilot/decide.py |
| Stage 9: spline adjusters in M0, reliability-capped and reliability-stratified sensitivities, signal-quality and population-loss summaries, `signal_quality` plot | stats/ |
| Rank-filtration ties broken by a fixed pseudo-random edge order, not edge index | topology/graph_topology.py |
| The dwPLI docstring no longer claims the estimator is unbiased under the null at 50 % overlap | connectivity/dwpli.py |

The shared-sign surrogates keep about 1 / (number of blocks) of a strong coupling (about 1/5 with 12 s
blocks in a 60 s window). In simulation (2026-12-14, a known coupling graph) this cost little: the data
readout's distance from the surrogate null in null SDs was 1.37 with shared 12-sub-epoch blocks vs
1.62 with the old per-pair 4-sub-epoch blocks at high signal quality, and equal at low. Rerun Stages 3-7
on the test data with this version (Stage 3 output changed: halves and surrogates).

### All usable windows for the window-mean readout (2026-12-14, user decision)

Stage 4 now writes `selected_window_id` = every usable primary-band window on days 1-2 (up to
`topology.max_windows`, 60: beyond it the fixed subset plus a seeded random choice of the rest) and
`static_window_id` = the fixed seeded subset of `analysis_minutes` windows, chosen exactly as before.
Window-mean candidates (`cand_*_win_*`, their per-window values and excess curves) use all selected
windows; patient-mean candidates (`cand_*_static_*`) use the fixed subset, because averaging more
windows changes that readout itself, not only its noise. The window-mean surrogate null pools at most
`topology.surrogate_null_vectors` (400) surrogate vectors. Stage 6 (bm_, nu_) is measured on all
selected windows, so the comparators match the primary readout; Stage 5 is unchanged (fixed count).
`analysis_minutes` stays the inclusion minimum. Stage 9 adds the sensitivity analysis "Window mean
over the fixed N minutes", and its clique counts and reliability-capped readout use the windows of
the primary key. The pilot uses `PatientInputs.z_static` for every patient-mean computation.
