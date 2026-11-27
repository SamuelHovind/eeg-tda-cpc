# Stage 9: comparing the CPC groups

> Describes the current (v1-based) statistics machinery, now Stage 9 after the 2026-11-26
> renumbering. It will be rewritten with the Stage 9 v2 work (CPC 1-2 / 3 / 4-5, the readout chosen
> in the pilot, incremental value over the benchmarks including clustering).

Two jobs, both patient-level (one landscape vector per patient; the patient is the unit of inference).
There is **no human EEG review** in this project; the group comparisons and the held-out benchmark
below are what carries the interpretation.

## 1. Compare the groups as wholes (`stats.curves`, `stats.primary`)

| Output | What it shows |
|---|---|
| Mean landscapes and Betti curves per group (CPC 1-5, 1-2, 3-5) | The groups' average shape, with 95 % patient-level bootstrap bands |
| Simultaneous curve test (`curve_association_test`) | Where on the filtration scale the curves covary with CPC (linear trend) or differ for 1-2 vs 3-5. Max-\|t\| permutation test, labels shuffled within strata, so the family-wise error over the whole curve is controlled and no smoothness is assumed |
| Same test after removing what covariates + benchmarks explain | Partial association: is the difference there beyond spread, dimension, amplitude, suppression? Squared benchmarks are included because topology depends on them non-linearly |
| Joint landscape test (primary) | One permutation test on the scale-normalized H0 + H1 landscape vector (PERMANOVA family). Reports R^2 and p for joint / H0 / H1; `trend` for CPC 1-5 (= between-group SS for a binary outcome), `anova` as a non-monotone check |
| Ordered-logit model on frozen landscape PCs | Effect sizes and the joint likelihood-ratio test of the PCs |
| Figures | `results/stats/<subset>/figures/<curve>_levelK.png` (group means with bands, difference curve, significant scales) |

H0 and H1 landscapes enter the joint test as separate blocks, each divided by its discovery-sample
total SD, with the locked weights `h0_h1_weighting` (shares of the squared distance).

## 2. Held-out classification benchmark (`stats.classification`)

Not a prognostic tool: it measures how well the groups separate on patients the model has not seen,
and whether topology adds to the classical benchmarks.

* Feature sets on **identical** patient-level folds: `benchmarks` (covariates + classical benchmarks),
  `topology` (landscape PCs), `combined`. The quantity of interest is the paired gain in AUROC of
  `combined` over `benchmarks` (bootstrap CI over patients). Topology-only AUROC proves little: it
  mostly recovers spread, dimension and amplitude.
* Everything fitted from data (scaling, PCA, C, gamma, number of PCs) is fitted inside the training
  fold; hyperparameters come from an inner CV. Models: logistic regression, linear SVM, RBF SVM
  (`stats.classification.models`; the first is the primary classifier).
* Positive class = worse outcome, always CPC 1-2 vs 3-5 (the ordinal Spearman correlation between
  out-of-fold score and the full CPC 1-5 is also reported).
* **Controls.** Label permutation (leakage check: all feature sets must give AUROC about 0.5);
  shuffled-topology null (topology rows exchanged between patients with similar benchmark profiles,
  p-value for the paired gain); leave-one-hardware-layout-out CV as the stand-in for held-out sites.
* Sensitivity at fixed specificity is reported as a **descriptive** readout only (its threshold comes
  from the same out-of-fold scores, so it is optimistic).
* Limits: bootstrap CIs condition on the CV procedure (they do not include training-set variability);
  CPC 4-5 is confounded by withdrawal of care, so a good AUROC may partly reflect what clinicians
  already see in the EEG, which is why the benchmark comparison, not the topology-only AUROC, counts.

## 3. Primary family, frozen features, sensitivities

* Primary family (Holm): the joint landscape test and the incremental-value likelihood-ratio test.
* **Frozen on discovery, never refitted on confirmation:** block scales, landscape PCA
  (`results/stats/discovery/frozen_*.npz/json`). `run_confirmation` checks they exist **before**
  taking the one-shot lock, so a missing artefact cannot spend it.
* Sensitivities re-run the joint test and the incremental value with one change: continuous
  background only, occupancy-equalised, raw scale, CPC 1-2 vs 4-5, Gaussian-null excess, alternative
  window length / band. Variants that Stage 4 did not compute (and non-neurological CPC 5, which
  needs a cause-of-death column the metadata lacks) are listed as unavailable with the reason.

## What the upstream stages must provide

Stage 9 cannot run on real data until these exist (contract in `stats/inputs.py`):

| From | Needed |
|---|---|
| Stage 4 | per patient `processed/topology/{pid}.npz` with `{landscape,betti}_h{0,1}_{norm|raw}[_variant]` arrays (n_levels, n_grid) averaged over subsamples; variants `cont`, `occ`, `excess`, `altwin`, `altband` for the sensitivities |
| Stage 6 | `processed/benchmarks.parquet` (patient_id + numeric benchmark columns, no missing values) |
| Stage 5 | per patient `recurrence_scalar`, `leave_and_return`, `autocorr_scalar` (secondary endpoint; without them it is reported as unavailable) |
| Stage 0 | patients / recordings / outcomes / split tables (exist) |
| Decisions | `landscape_grid`, `landscape_n_levels`, `h0_h1_weighting`, `landscape_n_components`, `outcome_coding`, `covariate_set` |

Stages 4-6 (v2) now write these files in their own formats; adapting the inputs is part of the
Stage 9 v2 rewrite.

## Validation on synthetic cohorts (`tests/synth_stats.py`)

300 patients (60 per CPC), real Rips persistence on 100-point clouds, 8 seeds per scenario, 299
permutations:

| Scenario | What is planted | Joint landscape test p < 0.05 | Incremental LR p < 0.05 |
|---|---|:-:|:-:|
| none | nothing | 0 / 8 | 0 / 8 |
| dimension | active dimensions fall with CPC (a classical benchmark tracks it) | 8 / 8 | 0 / 8 |
| shape | ring share grows with CPC at constant trace and participation ratio | 8 / 8 | 8 / 8 |

So a difference that only re-expresses spread/dimension is detected as a topology difference but is
**not** credited as incremental value, and one that classical benchmarks cannot see is. Two details
found while building this: a purely linear adjustment for benchmarks left false positives (6 of 8
adjusted curve tests in one cohort with `dimension`; 1 of 8 with squared benchmark terms), and a
purely rescaled cloud has no effect on normalized topology at all (scale normalization works).
These are simulations with planted effects, not evidence about the real data.

## Cost

Measured at n = 2000 patients with real settings on random data (2-core sandbox, one job):

| Step | Time |
|---|---|
| Joint landscape test, 10,000 permutations, 480 features | 5 s |
| One simultaneous curve test (240 grid points), 10,000 permutations | 0.6 s |
| Bootstrap bands, 2 groups x 2,000 resamples | 0.3 s |
| Nested-CV classification, one feature set, 5 folds x 3 repeats: logistic / RBF SVM | 24 s / 146 s |
| Ordered-logit refit, 30 / 50 columns | 1 s / 2 s |

The classification benchmark therefore costs roughly 3 feature sets x (24 + 146) s for the two
default models, plus the shuffled-topology null (`n_null` = 100 repeats of a 5-fold combined fit,
about 13 min for logistic) and the label-permutation check (about 2 min): about half an hour on one
core, parallelised over `n_jobs`. The incremental-value bootstrap needs two ordered-logit refits per
resample, so `stats.n_bootstrap_models` (default 500, about 17-33 min single core) is separate from
`n_bootstrap` and parallelised too. Real landscapes are correlated and may converge more slowly than
random features.
