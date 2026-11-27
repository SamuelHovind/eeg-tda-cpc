# Pipeline v2: within-window connectivity topology (PLAN, 2026-11-24)

Status: plan. Not built yet. It replaces the per-patient point-cloud design as the primary analysis
because most patients have one ~20 min clip (see docs/dataset.md). Values marked *proposed* are
pilot decisions to lock in `configs/decisions.yaml` before any outcome contrast. Evidence for the
choices: docs/simulations.md and the project notes on window length, persistent Laplacian and cost.

## Question

Do grouped CPC outcomes (1-2 / 3 / 4-5) differ in how phase-lag coupling is *arranged* across the
19 scalp electrodes on days 1-2 after arrest, beyond what mean coupling, classical graph measures
and routine quantitative EEG already explain?

## Tiers

| Tier | Patients | Object | Role |
|---|---|---|---|
| 1 | days 1-2, full 19-channel layout, enough clean minutes (~500) | one 19-electrode graph per window | primary + secondary, confirmatory |
| 1b | same, discovery split only for fitting | cohort cloud of all windows (171-d) | secondary (state space / Mapper) |

The per-patient cloud design, including its long-monitoring tier, is dropped (see below).

## Stages (renumbered 2026-11-26, in run order)

| # | Was | Stage | Runs | Outcomes |
|--:|--:|---|---|---|
| | | **A. Outcome-blind, secure side, before the lock** | | |
| 0 | 0 | Cohort: analysis set (days 1-2, 19 channels, duplicates), split, exclusion flow | secure | counts only |
| 1 | 1 | Harmonisation (19 ch, 128 Hz, notch 50+60 Hz) | secure | blind |
| 2 | 2 | Windows and sub-epoch quality checks | secure | blind |
| 3 | 3 | Connectivity per window and band (+ split halves, surrogates) | secure | blind |
| 4 | 7 | Within-window graph topology + nulls (window selection included) | secure | blind |
| 5 | 8 | Window-to-window variability | secure | blind |
| 6 | 9 | Classical benchmarks and nuisance covariates on the same windows | secure | blind |
| 7 | 4-5 | Pilot diagnostics and decision rules (pilot patients, aggregates only) | secure | blind |
| | | **B. Outside, between pilot and lock** | | |
| 8 | 10 | Validation: simulations at the measured pilot levels; lock | your machine | none |
| | | **C. Outcome-linked, secure side, after the lock** | | |
| 9 | 11 | Statistics: discovery, then one confirmation | secure | yes |
| 10 | 12 | Interpretation (Mapper deferred) | secure | yes |

Removed with the renumbering: old Stage 4-5 stubs (reliability pilot, PCA check) and old Stage 6
(patient clouds, `sampling/`), the recurrence and autocorrelation modules, and the decisions
`suppressed_windows_in_primary_cloud`, `sampling_bins`, `cloud_size`, `n_subsamples`,
`min_coverage_rule`, `recurrence_*`. Kept until Stage 9 is rewritten (its tests still use them):
`topology/persistence.py`, `stats/secondary.py`, `use_pca`, `pca_n_components`.

## Stage 0: cohort

- Recordings with `days_from_arrest` in {1, 2} (day 0 = arrest date; days 1-2 contain the 24-48 h
  epoch) and all 19 scalp channels. No imputation, no reduced montage.
- Possible duplicates (same patient, day, layout, sample counts) resolved from EDF headers; keep
  one copy. Contiguity of a patient's files recorded.
- Existing CPC-stratified discovery/confirmation split; the pilot is an outcome-blind subset of
  discovery.
- Exclusions (outside days 1-2, incomplete layout, duplicate copies; too few usable windows from
  Stage 4) are counted by CPC group in results/cohort_flow.csv.

## Stage 1: harmonisation (built)

EDF -> 19 channels in 10-20 order (legacy T3/T4/T5/T6 mapped), anti-aliased resampling to 128 Hz,
notches at 50 and 60 Hz, stored in the recording's own reference.

## Stage 2: sub-epochs, quality and windows

- Re-reference when loading: `average` *proposed*, `laplacian` as prespecified sensitivity.
- Windows: 60 s, non-overlapping (*proposed*; 30 s windows are used only for Stage 5).
- Sub-epochs inside each window, Hann taper, 50 % overlap:
  - theta-alpha (4-13 Hz, primary band): 2 s -> 59 per 60 s window
  - delta (1-4 Hz, secondary band): 4 s -> 29 per 60 s window (2 s gives only ~1 Hz resolution)
- Each sub-epoch is checked (flat/clipped channel, amplitude out of range, muscle power, mains
  power; absolute uV rules from Stage 2 as built). A window is kept if it has at least K clean
  sub-epochs; exactly K are used (seeded choice) so every window has the same estimation noise:
  K = 50 (theta-alpha), K = 25 (delta), *proposed*.
- Background descriptors per window: amplitude, suppression fraction (< 10 uV), burst-suppression
  ratio, continuity. Suppressed windows are kept and flagged (see Stage 4, nulls).

## Stage 3: connectivity

- Debiased wPLI^2 (Vinck 2011) per channel pair from the K sub-epochs, averaged over the band's
  frequency bins: a symmetric 19 x 19 matrix W per window and band, equivalently a 171-d edge
  vector z.
- The same estimate from the odd and the even sub-epochs (split halves), for the noise estimate.
- Null SD at K=59 (2 s, 50 %) is about 0.019 per edge; at K=29 about 0.027.

## Window selection per patient (inside Stage 4)

- Patient eligible if it has at least N_w kept 60 s windows on days 1-2. N_w = 10 *proposed*, set
  from the outcome-free count of clean windows (`coverage_counts.py` gives recorded minutes, an
  upper bound).
- Exactly N_w windows per patient are used (seeded random subset, repeated and averaged), so the
  patient summaries have comparable noise whatever the recording length.

## Stage 4: within-window topology

### The "point cloud"

There is no Euclidean point cloud in Tier 1. Each window gives a finite metric-like space whose
**points are the 19 electrodes**, with functional dissimilarity

    d_ij = 1 - clip(W_ij, 0, 1)

(strong coupling = close). The triangle inequality is not required: the complex is built from the
dissimilarities directly.

### Filtration

- Clique (flag) complex: an edge {i, j} enters at its filtration value; a triangle enters when its
  last edge does. Everything above triangles is irrelevant for H1.
- **Primary: rank (edge-density) filtration.** Edges enter in order of decreasing W; the filtration
  parameter is the edge density rho = (rank of the edge) / 171 in (0, 1]. This removes the overall
  coupling level (reported separately as mean W) and makes windows, patients and noise levels
  comparable.
- Secondary: absolute filtration on d (keeps the level; shown in the toy to be most noise-driven).

### Readouts per window and band

- H0: the 18 merge values are the minimum spanning tree; reported with the classical measures.
- H1 persistence diagram -> Betti-1 curve beta1(rho) on a 100-point grid and the first 3
  persistence landscapes.
- Null-relative curve: delta_beta1(rho) = beta1(rho) - E_null[beta1(rho)], where the null is a
  random edge order on 19 nodes (precomputed once from 10,000 random orders; it is the same for
  every window because the filtration is rank-based). Under heavy estimation noise the edge order
  becomes random and delta_beta1 shrinks to 0: noise attenuates the readout rather than creating
  loops, which is the property the absolute filtration lacks.
  For reference, a random edge order on 19 nodes gives a mean beta1 that peaks at about 11 loops
  at density 0.27 and is non-zero between densities of about 0.07 and 0.56 (300 random orders).
- Scalar summaries: area under delta_beta1, maximum H1 persistence (in rho), number of H1 bars
  beyond the null 95th percentile.
- Exploratory: persistent Laplacian Delta_1^{a,b} at densities (0.3, 0.4) and (0.4, 0.5), smallest
  positive eigenvalue (its nullity is persistent Betti-1).
- Noise estimate: every readout also computed on the two split halves.
- Coupling-above-noise check: fraction of edges above the time-shift surrogate threshold (channels'
  sub-epoch sequences circularly shifted against each other; 20 surrogates per window).
- Spatial check (exploratory): delta_beta1 of a graph whose weights depend only on electrode
  distance, to see whether loops follow scalp geometry.

### Patient-level readouts

- **Primary:** mean over the N_w windows of delta_beta1(rho), theta-alpha band.
- Static: the same topology on the patient's mean matrix (average of the N_w matrices).
- Scalars: mean area under delta_beta1, mean max persistence; delta band versions secondary.

## Stage 5: window-to-window variability (secondary)

- Variability windows of `variability_window_s` (30 s proposed, 60 s the alternative; piloted),
  analysis_minutes x 60 / variability_window_s of them per patient (seeded random subset of the
  usable ones).
- Per window, on the full estimate and its split halves: area under the excess Betti-1 curve
  (Stage 4 readout) and log characteristic path length (Stage 6 comparator; Kustermann et al.
  use the variance of the raw path length, which grows as 1/coupling^2, so the log is used:
  its SD is a relative variability that does not depend on the coupling level).
- Per readout, the noise-corrected SD: sqrt(max(observed variance - mean (half1 - half2)^2 / 4, 0)).
  The raw SD and the noise variance are kept for the pilot checks and as a sensitivity.
- No time ordering (lags, autocorrelation): most recordings are too short for it.

## Stage 6: classical benchmarks (same windows) - kept deliberately short

TDA is the main analysis; the benchmarks are the standard measures of comparable post-arrest EEG
studies, computed on exactly the windows Stage 4 used (`selected_window_id`), and nothing more:

- quantitative EEG: amplitude, suppression fraction, relative delta and theta-alpha power,
  spectral entropy;
- connectivity level: mean dwPLI^2 (primary band, as estimated, not clipped);
- graph measures (weighted, Brain Connectivity Toolbox conventions): clustering coefficient
  (Onnela) and log characteristic path length with edge length 1 / dwPLI^2 (the measures of
  Kustermann et al. 2020; its window-to-window variance is Stage 5), and global efficiency with the
  same edge length (Carrasco-Gomez et al. 2021; added 2026-11-26). Edge length 1 - dwPLI^2 was
  dropped (2026-11-26): at realistic dwPLI^2 every shortest path is then the direct edge and the
  path length is exactly 1 - mean dwPLI^2.

Nuisance covariates, for adjustment and the pilot checks only: recorded minutes, share of unusable
windows, edge noise from the split halves, day (1 or 2). The background class from Stage 2 is used
only for the continuous-background sensitivity. Not included (decided 2026-11-26): density-
normalised graph measures, modularity, Fiedler value, MST, a benchmark-set decision; the short
fixed list is itself the pre-registration.

## Stage 7: outcome-blind pilot gates (lock before outcome)

1. Split-half reliability of each readout across windows (patient level).
2. Not explained by estimation noise: readouts adjusted for the split-half noise level keep their
   between-patient spread (split-half reliability alone passed pure noise in the toy).
3. Redundancy: R^2 of each readout from the classical set, on pilot patients.
4. Choices to lock: band (theta-alpha *proposed*), reference, window length (60 s *proposed*), K,
   N_w, rank vs absolute filtration, landscape grid, whether the persistent Laplacian stays.

## Stage 9: statistics

- Outcome: grouped CPC 1-2 / 3 / 4-5 as ordinal; 1-2 vs 4-5 as sensitivity.
- Primary test (one): mean delta_beta1(rho) curve differs across groups, simultaneous curve test
  with permutation, adjusted for nuisance covariates.
- Incremental value: ordinal model with classical + nuisance vs + topology scalars; cross-validated
  discrimination and calibration, patient-level bootstrap CIs.
- Secondary: static readout, delta band, variability, persistent Laplacian, absolute filtration.
- Sensitivities: laplacian reference; excluding suppressed windows; day 1 vs day 2; duplicates
  removed; N_w = 5 and 20.
- Discovery first, then exactly one confirmation run with everything locked.

## Stage 10: interpretation; cohort state space (Mapper) deferred

Mapper is deferred (decided 2026-11-26): the stub stays, nothing in the main question depends on
it. The plan below is kept for later.


- **This is the real point cloud:** every kept 60 s window of every discovery patient is one point
  z in R^171 (about 10,000 points). Two versions: as is (level) and patient-centred (z minus the
  patient's mean window; dynamics).
- PCA (components fixed in the pilot), then Mapper (lens: first two PCs; cover and clustering fixed
  in the pilot) fitted on discovery only. Confirmation patients are projected, not refitted.
- Patient readouts: occupancy of Mapper nodes, dwell time, transition entropy.
- Interpretation without human review: which edges and regions drive the windows in nodes or
  loops that differ by group.

## Dropped (decided 2026-11-24)

The per-patient point-cloud design is abandoned, including the descriptive run on the ~55
long-monitoring patients. The v1 patient-cloud and recurrence stages and their decisions were
removed in the 2026-11-26 renumbering (see the stage table above). Window selection is done inside
Stage 4 (decision `analysis_minutes`, converted to windows).

## Stage 2 as built (2026-11-24)

Windows at two scales (60 s primary, 30 s variability) in one table; per-band sub-epoch QC with a
clean mask, K = floor(0.85 x n_max) and `usable_{band}`; background per window. Details in
docs/pipeline.md. Decisions: `window_length_s` (60), `variability_window_s` (30),
`sub_epoch_design` (per band), `clean_subepoch_fraction` (0.85); `window_overlap` is retired.

## Stage 3 as built (2026-11-24)

dwPLI^2 per window and band from the clean sub-epochs (`subepoch_count_rule`, proposed
`all_clean`; `fixed_k` as the alternative), odd/even split halves, a within-window surrogate null
on the primary band (circular shifts of each channel's sub-epoch sequence, at least 2 sub-epochs
apart, pooled 95th percentile, `frac_edges_above_null`), and window benchmarks (amplitude, band
power, mean dwPLI^2, n_used). Writes the Stage 4 contract plus `_var` arrays for Stage 5. On
synthetic data: uncoupled pink noise gives about 5 % of edges above the null; a planted lagged
alpha source in 6 channels is found in every window. Details in docs/pipeline.md.

## Stage 6 as built (2026-11-26)

Nuisance covariates on the Stage 4 windows (`nu_recorded_min`, `nu_frac_unusable`,
`nu_edge_noise_sd`, `nu_day`), exclusion markers that follow Stage 4, and the `collect` step
writing the cohort table. Comparators, all built: `bm_amplitude`, `bm_suppression`,
`bm_rel_theta_alpha`, `bm_rel_delta` (window table), `bm_mean_dwpli`, `bm_clustering`,
`bm_log_path_length` (log scale since 2026-11-26), `bm_efficiency` (benchmarks/graph_measures.py, numpy only, clustering and path
length identical to networkx in tests), `bm_spectral_entropy` (Stage 3, added 2026-11-26). Stage 9
now reads the table: `bm_` columns are comparators, `nu_` columns adjust only when named in
`covariate_set` (proposed: sex + the four nuisance covariates), incomplete rows are dropped and
counted.

## Stage 5 as built (2026-11-26)

`temporal/variability.py` and `temporal/stage.py`: the readouts above on the Stage 3 `_var` arrays,
output `processed/temporal/{pid}.parquet` (`sd_`, `sd_raw_`, `noise_var_` per readout, n_windows,
window_s) or an `.excluded.json`. Stage 5 refuses variability windows cut at another length than
`variability_window_s` (rerun Stages 2 and 3). New decision `analysis_minutes` (8 proposed = the
10-minute group, 16 = the 20-minute group) replaces `n_windows_per_patient`: Stages 4 and 5 both
convert it to windows, so they cover the same number of usable minutes. In a synthetic check the
correction recovers the true spread (raw variance overstates it by the noise variance). Stage 9
still expects the v1 recurrence columns for its secondary endpoint and reports it unavailable;
switching it to these readouts is the next step there.

## Stage 0 analysis set as built (2026-11-26)

Days 1-2 (`cohort.analysis_days`), 19 channels, duplicate copies removed from EDF header start
times (`possible_duplicate` kept when the start time is unreadable), contiguity recorded; only
`analysed` recordings reach Stages 1-3, ineligible patients get split subset `ineligible`, and
`results/cohort_flow.csv` counts every step by CPC group with cells under 5 masked. Details in
docs/pipeline.md.

## Stage 4 edge ranking (2026-11-26)

Decision `edge_ranking` (`raw` | `node_residual` | `residual_perm`, proposed node_residual): the raw-ranking Betti-1
excess is lowered by uneven electrode strength alone; node_residual ranks the electrode-level
residuals of the edges' normal scores, against a matching null. Both rankings are stored so the
pilot can choose outcome-blind (pilot/electrode_strength.py). Details and numbers in
docs/pipeline.md and decisions.yaml.

## Stage 4 candidate readouts (2026-11-27)

Every combination of ranking (raw, noderes, noderes_dist, residperm, residperm_dist), null (own,
surrogate), aggregation (window mean, patient-mean matrix) and readout (excess AUC, longest bar,
bars above the null) is stored as `cand_*`, so the pilot decides `edge_ranking`, `residual_terms`,
`topology_null`, `topology_aggregation` and `primary_readout` without rerunning. Stage 3 stores the
surrogate edge vectors this needs. Details in docs/pipeline.md.

## Stage 4 as built (2026-11-24)

- `topology/graph_topology.py`, numpy only (secure side): rank and absolute edge filtrations,
  flag-complex H0 (union-find) and H1 (mod-2 reduction with bitset columns), identical to ripser in
  tests, about 1.6 ms per window; random-order null (`rank_null`, 2000 orders, computed once per
  run, `topology.rank_null_orders`); excess curves; scalars; persistent Laplacian; split-half
  noise variance; seeded selection of exactly analysis_minutes x 60 / window_length_s usable windows.
- `topology/stage.py` reads the Stage 3 contract (`z_{band}`, `z_{band}_halves`, `usable_{band}`,
  `window_id`) and writes curves named for Stage 9 (`{betti|landscape}_h{0|1}_{norm|raw}[_variant]`,
  variants `excess`, `static`, `static_excess`, `..._altband`), plus `scalar_*`, `window_*`,
  `noise_var_*`. Too few windows: no topology file, a `.excluded.json` with counts.
- Measured on synthetic windows: a random edge order gives a Betti-1 curve peaking at about 11
  loops near density 0.27; the null's 95th percentile of the longest H1 bar is about 0.43 in
  density, so "bars above the null" is a strict readout. A planted 4-electrode loop is born at
  density 4/171 and passes it; heavy noise shrinks the excess area toward 0.
- Not yet: Stage 9 pointing its primary test at the `excess` variant.

## Cost

About 1-2 h for a full Tier 1 pass on a 2-core laptop (measured per step: dwPLI^2 3.4 ms per
window and band, H1 on 19 nodes 0.3 ms, persistent Laplacian 0.5 ms; the time-shift surrogates
dominate). The rank-filtration null is computed once. Everything except resampling can be
numpy-only for the secure side.
