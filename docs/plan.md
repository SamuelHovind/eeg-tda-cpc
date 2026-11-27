> Archived v1 plan: stage numbers here are the OLD ones (see docs/pipeline_v2.md for the 2026-11-26
> renumbering and what was removed).

# Project plan (as agreed)

Source: the TDA project discussion (merged plan, then the Stage 0-12 pipeline). This file is the
short version that the repository is organised around.

## Question

Do CPC groups differ in **(1) the topological shape** of their connectivity-state clouds and
**(2) the temporal organisation** of how they move through those states, beyond what location,
spread, dimension, amplitude and classical temporal statistics explain? And which windows/states
account for the difference?

This is a **group-difference study**, not a prognostic tool: a held-out classifier is included only as a
benchmark of how well the groups separate (see below). Loops (H1) are one readout of
whole-cloud shape, not the hypothesis: the study does not bet on persistent loops existing.

## The object

`EEG -> band-pass -> phase/cross-spectrum -> debiased wPLI per non-overlapping window -> z_w in R^171`
(19 channels, upper triangle). One **cloud per patient** (one point = one whole connectivity
network); persistent homology is computed on that cloud, i.e. loops live in the space of networks,
not inside any network. Within-network beta_1 is deferred.

## Design

| Component | Decision |
|---|---|
| Inclusion | Comatose at 24 h; CPC timing documented; coverage and exclusions tabulated by CPC and site |
| Epoch | Primary 24-48 h post-ROSC |
| Connectivity | One estimator (debiased wPLI from Hann sub-epochs, with optional 50 % overlap: `sub_epoch_design`), one band, window length (30 vs 60 s) chosen by blinded split-half reliability |
| Distance | Euclidean on full edge vectors by default; patient-weighted PCA only if it preserves within-patient distances |
| Sampling | Equal windows per patient from clock-time bins; repeated subsamples averaged; **patient is the unit of inference** |
| Primary (shape) | One joint test on scale-normalised H0 + H1 landscapes, weighting fixed in discovery; H0 and H1 also reported separately; raw diagrams and Betti curves descriptive |
| Benchmarks | Background continuity and suppression, band power, mean connectivity, spread, effective dimension, per-patient reliability |
| Key controls | Within-continuous-background analysis; occupancy-equalised sensitivity; Gaussian null as sensitivity only |
| Pipeline validation | Multivariate spectrum-preserving surrogates and simulated known state changes |
| Secondary (temporal) | R_i(lag) over prespecified lags + one summary scalar; leave-and-return variant; compared with autocorrelation |
| Group comparison | Mean landscapes and Betti curves per CPC group with bootstrap bands, simultaneous permutation test of where on the filtration scale groups differ (raw and adjusted for benchmarks) |
| Held-out benchmark | Patient-level nested CV on benchmarks / topology / combined with identical folds; paired AUROC gain over benchmarks; label-permutation and shuffled-topology controls; leave-one-layout-out |
| Exploratory | Outcome-blind Mapper atlas with frozen assignment, compared with simple clustering; quantitative description of the driving scales, patients and windows (no human EEG review) |
| Outcome analysis | All five CPC categories shown; ordinal or 1-2 vs 3-5 primary; 1-2 vs 4-5 sensitivity; replication on held-out patients/sites |
| Deferred | Delay-embedded PH, node enrichment, transition entropy, 12-72 h evolution, within-network beta_1 |

## Normalisation (decided)

No per-patient z-scoring of raw EEG or connectivity edges: outcome is a patient-level variable and
per-patient normalisation removes between-patient variance, which is where outcome differences live.
Normalise only what the analysis should be invariant to (scale of the cloud, via median pairwise
distance) and keep what was removed as a measured benchmark. Site, sedation, age and timing are
handled in the design and model.

## Principles the code enforces

1. **Outcome-blindness is structural.** Stages 1-10 run inside `outcome_blind()`; reading the
   outcome table there raises `OutcomeAccessError`. Outcome-linked variables live in a separate table.
2. **Decisions are locked, with an audit trail.** `configs/decisions.yaml` lists what the pilot
   must fix; `eegtda decisions lock` records each lock (value, timestamp, rationale) in
   `configs/decisions.locked.yaml`. Stages refuse to run without their decisions.
3. **Confirmation runs once.** `eegtda confirm` requires every decision locked and creates
   `results/stats/confirmation.lock` atomically; a second run is refused.
4. **Raw and normalised scale are both kept**; location (mean connectivity) is a benchmark, since
   Vietoris-Rips is translation-invariant.

## What each outcome means

| Result | Interpretation |
|---|---|
| No group difference in shape or temporal endpoint | Clear negative: topology of dwPLI state clouds at this scale does not separate the groups |
| Shape difference that vanishes after benchmarks/controls | TDA recovers spread, dimension or amplitude information that simpler features carry |
| Shape difference that survives controls, within-continuous-background, and replication | Candidate new descriptor of the state repertoire; interpret via the scales, patients and windows that drive it (quantitative; no human review) |
| Topology separates the groups but adds nothing to the benchmarks in the incremental and held-out comparisons | TDA re-expresses spread/dimension/amplitude here |
| Temporal endpoint differs, shape does not | Groups differ in how states recur, not which states exist; note this endpoint is recurrence quantification, not TDA |

## Phases

0. **Audit and pilot** (outcome-blind): coverage by CPC/site; reliability pilot; metric check; surrogates and simulation; lock decisions.
1. **Discovery**: full pipeline on discovery data; fix remaining choices; write down the confirmatory tests.
2. **Confirmation**: run the locked analysis once.
3. **Interpretation**: quantitative description of the driving filtration scales, patients and windows (benchmarks, background mix, existing annotations). There is no human EEG review.

## Dataset constraints

The private dataset's metadata (no site, only sex as covariate, CPC at discharge, day-resolution time)
narrows parts of this plan. See [`dataset.md`](dataset.md) for what is affected and what must be decided.
Stage 11 is described in [`stage11.md`](statistics.md). With no human review the background classes
(automated absolute-uV rules) are never validated by a reader: treat them as benchmarks and controls,
and check that the within-continuous-background control survives several thresholds.
