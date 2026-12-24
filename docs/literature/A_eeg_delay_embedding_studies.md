# Persistent homology of delay-embedded EEG: published practice

Compiled 2026-12-24. The comparison design ("ours") is: H1, 5 s segments at 128 Hz, 19 electrodes stacked with 7 delays each (133-dimensional cloud), delay = first zero of the autocorrelation, 300 farthest-point-sampled (FPS) points, full Vietoris-Rips (VR) filtration, bar lengths divided by the median distance, averaged over segments.

## Main findings

- **No study found builds our cloud.** No study joins all scalp electrodes *and* seven delays. The nearest precedents are two 2026 preprints that share an author, joining 3 electrodes x 7 delays (Bhaduri) or an unstated number of electrodes x 7 (PHINN-EEG, a protocol with no results).
- **Peer-reviewed delay-embedded EEG work on several electrodes uses one cloud per channel** (4 of 4 studies). Studies that join many channels in one cloud usually drop the delays (6 studies).
- **The commonest summary family is Betti numbers, Betti curves or bar counts (8 of 19 studies)**, then total persistence (7), persistent entropy (6), landscapes (5) and longest bar (4).
- **There is direct evidence that persistence size follows signal amplitude.** In Xu's thesis benchmark, z-scoring the EEG before embedding cut mean accuracy with average persistence from 60.7% to 51.6%. The authors' journal abstract reports a theoretical and experimental link between persistence and spectral power.
- **Only one study with results (Bhaduri) tested against surrogates.** Its topology exceeded linear surrogates but added nothing to spectral features.

## How to read this file

- "Full text" = methods and results read. PMC papers were read as their own text in keyword-selected passages, not cover to cover. arXiv, repository and thesis texts were read through an automatic summary of the full text, so **check an exact number against the paper before quoting it in the thesis**.
- "Not stated" = not found in what was read. It may be in a supplement that was not opened.
- "Combined" = channels joined in one cloud. "Per channel" = one cloud per electrode.
- All DOIs below resolved. For journal DOIs, title and first author matched Crossref. arXiv DOIs resolved, but Crossref holds no title for them; titles were taken from arXiv.
- None of the Crossref-registered papers carries a retraction mark. This was not checked for the arXiv records.

## Table 1. Studies with a delay embedding

| # | Study | Read | Signal, task | Cloud | Dimension; delay; how chosen | Window | Normalisation | Points | Complex; degrees; filtration limit |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [Bhaduri 2026](https://doi.org/10.48550/arXiv.2612.11605) **preprint** | Full text | Sleep EEG before awakening; dream report or not; 1,421 awakenings, 167 people, 5 datasets | **Combined**, Fp1+C3+O1 | 7 per channel (21 total); 22-31 samples at 128 Hz; first autocorrelation zero, fixed per dataset | 5 s, 1 s stride, last 30 s | Robust z-score per channel | At most 500, FPS | VR; computed to H2, features from H1 and H2; Betti read at one scale, picked from 4 distance percentiles inside training folds (surrogate test: 10th percentile). Overall limit not stated |
| 2 | [Takahashi 2026, PHINN-EEG](https://doi.org/10.48550/arXiv.2607.09662) **preprint, protocol only, no empirical results** | Full text (end truncated) | Same dream EEG problem | **Combined**; channel number not stated | 7 per channel (sweep 5/7/10/15 planned); first autocorrelation zero; false nearest neighbours (FNN) in a pilot | 5 s, 1 s stride, 100 Hz | Robust z-score per channel | At most 500, FPS (maxmin) | VR; H0-H2; Betti at 10th percentile; landscape and entropy capped at 25th percentile |
| 3 | [Xu 2025](https://doi.org/10.1088/1741-2552/add8bd), J Neural Eng | Journal: **abstract only**. Methods from the first author's [thesis, ch. 4](https://theses.fr/2023ESAE0008/document) | Motor imagery (2 datasets) and workload (1); the thesis chapter covers BCI IV 2a only | **Per channel**, features concatenated | Thesis: 4; 8 samples; minimum mutual information (MI) and FNN on 30 trials per subject, then averaged | Not stated | None in main pipeline; z-score tested | Not stated | VR; up to "3-dimensional" (66 features = 22 channels x 3 degrees); limit not stated |
| 4 | [Altındiş 2021](https://doi.org/10.1016/j.bspc.2020.102196), Biomed Signal Process Control | Full text | Motor imagery, C3 and C4, 8 subjects | **Per channel** | 5 (3-5); 1 sample (4 ms); FNN grid over both | 1 s (50, 150, 250 points compared) | Not stated | All 250 | VR; H0, H1 (tests on H1); **truncated** at radius/25 |
| 5 | [Yan 2023](https://doi.org/10.1109/TCDS.2022.3174209), IEEE TCDS | Full text of [arXiv version](https://doi.org/10.48550/arXiv.2203.06895) | Emotion, DEAP (32 ch) and DREAMER (14 ch) | **Per channel and per band** | Text conflicts: d=10, τ=8 or d=8, τ=10; average MI + FNN | 1 s, 25% overlap (0.5-4 s tested) | Not stated | Not stated | VR; H0-H2; limit not stated |
| 6 | [Cai 2024](https://doi.org/10.48550/arXiv.2404.06676) **preprint** (also [SSRN](https://doi.org/10.2139/ssrn.4801266)) | Full text | ADHD v controls, 61+60 children, 128 Hz | **Combined** after per-channel reconstruction; 6 of 19 electrodes | 2; 10 (units not stated); multivariate MI + FNN | 4 s | Not stated | 140 per channel kept by density filter; final number not stated | VR; H1 only; limit not stated |
| 7 | [Yamanashi 2021](https://doi.org/10.1038/s41598-020-79391-y), Sci Rep | Full text (supplement not read) | **Delirium in inpatients**, 274 + 265 enrolled | **Per channel** (Fp1-A1, Fp2-A2) | Not stated in main text (supplement) | 2 s | Not stated | Not stated | Complex not stated; H1; limit not stated |
| 8 | [Bischof 2021](https://doi.org/10.48550/arXiv.2102.07669) **preprint** | **Abstract only**, plus the review by [Xu 2021](https://doi.org/10.3389/fnins.2021.761703) | Eyes open v closed, Bonn (single channel) | Single channel | Not stated | Not stated | Not stated | Downsampling studied | Not stated |
| 9 | [Lucas 2025](https://doi.org/10.1103/pqr6-znq7), Phys Rev Research | Full text of arXiv 2412.01911 | Zebrafish local field potential, seizure v background | Single electrode | Values not stated; "standard techniques" in giotto-tda | Not stated (variable) | Not stated | Not stated | VR; H0, H1; limit not stated |
| 10 | [Domínguez-Monterroza 2025](https://doi.org/10.1371/journal.pone.0337620), PLOS One | Full text | Heart-rate variability v age, 127 children | Single series | 3; 10 beats; average MI, FNN and Cao suggested 6-9 but 3 was used | 3,000 beats | z-score | Subsampling not stated | VR; H1; limit not stated |
| 11 | [Chung 2021](https://doi.org/10.3389/fphys.2021.637684), Front Physiol | Full text | Heart rate, sleep v wake | Single series | **120**; 1 sample at 4 Hz; fixed | 90 s | Median subtracted | 360 samples per window; subsampling not stated | VR (H0, H1) plus sublevel set (H0); limit not stated |
| 12 | [Yan 2020](https://doi.org/10.3390/s20072006), Sensors | Full text | Gait strides, neurodegenerative disease | Single series | 2; τ = 5-8 tried | 5 min walk | Not stated | Resampled to 50 | VR; H1 used; limit not stated |
| 13 | [Emrani 2014](https://doi.org/10.1109/LSP.2014.2305700), IEEE Signal Process Lett | Full text of arXiv 1305.3879 | Wheeze in breath sounds, 9 recordings | Single series | 2; near the autocorrelation zero (text inconsistent) | Not stated | [-1, 1] | 100 of about 4,000, random | VR; H0, H1; limit not stated |
| 14 | [Ren 2023](https://doi.org/10.3389/fnins.2023.1153386), Front Neurosci | Full text | ECG signal quality, 12-lead and single-lead | 12 leads combined; single lead alone | Sliding-window vectors, dimension about 20-120; tuned on accuracy | Sub-windows 0.1-5 s (text inconsistent) | Min-max | Not stated | VR (H0, H1) and sublevel set; limit not stated |

## Table 2. Multichannel EEG clouds without delays

Each time sample is a point with one coordinate per channel, except in Wang 2023.

| # | Study | Read | Signal, task | Cloud | Window | Normalisation | Points | Complex; degrees |
|---|---|---|---|---|---|---|---|---|
| 15 | [Fernández 2026](https://doi.org/10.1063/5.0326217), Chaos | Full text of [arXiv 2211.02523v2](https://arxiv.org/abs/2211.02523) (published version: abstract) | Seizure; iEEG, EEG, MEG; 6 patients in the arXiv version | All 9-171 channels; a per-channel delay version (d=3, τ=0.1 s) for 2 patients | 1-2 s, every 0.5 s | Not stated | About 400-625, all samples | VR; H0, H1 |
| 16 | [Varley 2021](https://doi.org/10.1098/rsos.201971), R Soc Open Sci | Full text | **Propofol, ketamine, awake**; macaque ECoG | All 124-126 channels; **cosine distance** | 10 s ("largest computationally tractable") | z-scored as a set | 9,900, all samples | VR; cycles (H1) analysed |
| 17 | [Rutkowski 2024](https://doi.org/10.3389/fnagi.2023.1294139), Front Aging Neurosci | Full text (supplement not read) | Mild cognitive impairment | All 8 channels | 2 s | Not stated | Not stated | Ripser; cycles |
| 18 | [El-Yaagoubi 2024](https://doi.org/10.3389/fninf.2024.1387400), Front Neuroinform | Full text | One seizure patient, 19 bipolar electrodes | All channels | 50 samples in simulation; EEG value not stated | Not stated | One per sample | VR; H0-H2 |
| 19 | [Wang 2023](https://doi.org/10.3389/fphys.2023.1227952), Front Physiol | Full text | Seizure detection, CHB-MIT, Siena, Bonn | All 19 channels; **points are channel sub-segments**, coordinates are time samples | 2 s | Not stated | 19-152 | VR; H0, H1 |
| 20 | [Zheng 2024](https://doi.org/10.3390/math12111727), Mathematics | Full text | Motor imagery (3 and 118 ch), spatial task (64 ch) | All channels, after Hilbert-Huang transform; per-channel delay embedding (d 3 or 5, τ 1) as comparator | 8, 100, 200 ms | Not stated | One per sample | VR; H0, H1 |

## Table 3. Features, tests and results

"Short bars" = explicit removal of short-lived bars.

| Study | Persistence summaries | Short bars | Classifier or test; split | Spectral baseline | Surrogates | Main result |
|---|---|---|---|---|---|---|
| Bhaduri 2026 | Mean, SD, min, max and slope over windows of β1 and β2 at one scale; landscapes; entropy; total persistence (244 features) | Not stated | XGBoost; 5-fold grouped by person, x10 | **Yes** | **Yes**, multivariate IAAFT per window | Mean β1 7.91 v 5.88 in surrogates; non-REM AUC topology 0.58, spectral 0.61, both 0.63 (gain +0.013, CI -0.013 to +0.043); no transfer between datasets |
| PHINN-EEG 2026 | Betti curves over time, landscapes, entropy, Euler characteristic, share of bars above a bootstrap noise level | Via that share | Planned: XGBoost, leave-one-dataset-out | Planned | Planned | **None: figures are projections** |
| Xu 2025 | Betti numbers, entropy, landscape norm, average persistence | Not stated | 5 classifiers; 10-fold within subject, leave-one-subject-out between | **Yes in effect** (common spatial patterns, Riemannian) | Not stated | Thesis: within subject best 63.2% v about 80% for baselines; between subjects entropy 76.4% v Riemannian 68.0% |
| Altındiş 2021 | Betti number at the end of a truncated filtration; barcodes | Not stated | Paired t-tests | No | No | β1 differed between hands at C4, p=0.0027, only for the chosen parameters |
| Yan 2023 | First landscape, averaged per degree | Not stated | Random forest; shuffled 80/20 within subject | Literature values only | Not stated | Accuracy about 99% |
| Cai 2024 | Persistence image (maximum pixel). Comparators: entropy, landscape, Betti | **Yes**, density filter on the diagram | k-nearest neighbours; split not stated | No | No | Image 78.3%, landscape 74.4%, entropy 71.1%, Betti 53.7% |
| Yamanashi 2021 | **Area under the H1 Betti curve** (= total H1 persistence) | Not stated | ROC, DeLong; second cohort | **Yes** (3 Hz / 10 Hz power ratio) | No | AUC 0.82 and 0.84 v 0.72 and 0.76; second cohort 0.78 v 0.67; parameters re-tuned per device |
| Bischof 2021 | Betti-number series; graph spectra | Not stated | CNN | Not stated | Not stated | Abstract gives no figures |
| Lucas 2025 | Total persistence, entropy, persistent Betti numbers | Not stated | Permutation ANOVA | Not stated | Not stated | Seizure v background explained 24% (total), 67% (entropy), 74% (Betti) of H1 variance |
| Domínguez-Monterroza 2025 | Number of bars, total, maximum, mean, entropy; landscape distance | "Where necessary"; threshold not stated | Kruskal-Wallis | Time-domain HRV correlations only | No | All five differed by age; mean persistence v ln(SDNN) r=-0.75 |
| Chung 2021 | 16 "persistence statistics": mean, SD, skew, kurtosis, quartiles, entropy of bar midlife and lifespan | No | SVM; trained on one database, tested on 3 others | Literature values only | No | Wake-sleep AUC 0.82 on the first validation set |
| Yan 2020 | H1 landscape | No | Several; leave-one-out | No | No | Best AUC 0.83-0.98, best τ chosen per task |
| Emrani 2014 | Presence of a long H1 bar | Threshold not stated | Rule | No | No | 98.39%, from 9 recordings |
| Ren 2023 | Barcode or diagram **image** to GoogLeNet | No | 10-fold, segments split at random | No | No | 95.2% (12-lead), 98.6% (single lead) |
| Fernández 2026 | Total persistence H0, H1; Wasserstein-1 distance between successive diagrams | Not stated | Kruskal-Wallis per patient | Spectrogram shown; permutation entropy compared | Not stated | Total persistence ictal v interictal p<0.0001 in 3 tested patients |
| Varley 2021 | Maximum persistence; total number of cycles; maximum of the Betti curve | No | Kruskal-Wallis | No | No | Cycles: awake 418, ketamine 191, propofol 64. **Maximum persistence did not differ** |
| Rutkowski 2024 | Number and maximum number of cycles, maximum persistence, normalised entropy, maximum and median persistence **ratio** | Not stated | Leave-one-subject-out | No | No | Accuracy 93-96%; fewer cycles in impairment |
| El-Yaagoubi 2024 | Total persistence over time | No | Permutation of cumulative sums | No | No (deviations permuted) | Change at seizure in H0-H2, one patient |
| Wang 2023 | Barcode **image** to GoogLeNet | No | Fragments split 70/30 | No (literature) | No | 97.05% accuracy |
| Zheng 2024 | Area under Betti curves H0, H1. Comparator: Betti at 5 scales | Not stated | Random forest; within subject; competition test set | No (literature) | No | Kappa 0.70 on Data 1 test set; per-channel comparators 55% and 61% accuracy v 93% in training folds |

## Answers

### 1. Most common summaries

Count over the 19 studies with an analysis (PHINN-EEG excluded: no results). A study counts once per family; summaries used only as comparators are not counted. My coding.

| Summary | All 19 | Delay-embedded EEG or LFP (8) |
|---|---|---|
| Betti numbers, Betti curve **or** number of bars | **8** | **5** |
| Total persistence (= area under the Betti curve) | 7 | 3 |
| Persistent entropy | 6 | 3 |
| Persistence landscape | 5 | 3 |
| Longest bar | 4 | 0 |
| Mean or other statistics of bar lengths | 3 | 1 |
| Barcode image into a CNN | 2 | 0 |
| Persistence image | 1 | 1 |
| Wasserstein distance between diagrams | 1 | 0 |
| Birth/death ratio | 1 | 0 |

- Total persistence and Betti-curve area are the same number (each bar adds its own length to the area). Reporting both adds nothing.
- No study read used bottleneck amplitude.
- Head-to-head results disagree. Average persistence won in Xu 2025, the persistence image in Cai 2024. In Lucas 2025 Betti numbers and entropy separated states better than total persistence. In Varley 2021 cycle counts separated states and the longest bar did not.

**On "total persistence and entropy mostly show how slow the EEG is".** The literature supports part of this.

- *Amplitude:* Xu's thesis found that average persistence and landscapes lost their accuracy after z-scoring (60.7% to 51.6%, and 55.8% to 50.3%), while Betti numbers and entropy hardly changed. It says these features may be "using the spectral power of the signal in the guise of topological features". Our division by the median distance should remove overall amplitude.
- *Slowness:* scaling does not remove spectral shape. No summary in this literature has been shown to be free of it. Bhaduri's answer is a comparison, not a new summary: multivariate IAAFT surrogates per window, plus a test of what topology adds to spectral features.

### 2. Combined or per channel

| Multichannel practice | Studies |
|---|---|
| Per channel, with delays | Xu 2025, Altındiş 2021, Yan 2023, Yamanashi 2021 (all peer-reviewed) |
| Combined, with delays | Bhaduri 2026 (3 electrodes), PHINN-EEG 2026 (number not stated), Cai 2024 (6 electrodes): all preprints |
| Combined, no delays | Fernández, Varley, Rutkowski, El-Yaagoubi, Wang, Zheng (all peer-reviewed) |

- With delays, per channel is usual. Without delays, combined is usual.
- Zheng 2024 is the one direct comparison: combined clouds did much better (92.7% v 55-61% on training folds), but the combined arm also used a different signal transform, so the gain cannot be credited to combining alone. Which comparator used the delay embedding was not clear from what was read.
- The PHINN-EEG authors call the joined delay cloud a heuristic without a reconstruction guarantee.

### 3. Usual parameters

| Parameter | Usual | Range | Ours |
|---|---|---|---|
| Homology degree | H1 in all 18 studies where it is known; H0 also in 11 | H2 in 4 (Bhaduri, Xu, Yan 2023, El-Yaagoubi) | H1 |
| Dimension per channel | 2-5 | 2 to 120 | 7 |
| Delay rule | MI (Xu, Yan 2023, Cai, Domínguez-Monterroza) | First autocorrelation zero: Bhaduri, PHINN-EEG, roughly Emrani. Fixed or tuned: the rest | First autocorrelation zero |
| Delay size in EEG | 4-80 ms where convertible | 100 ms (Fernández, side analysis); 172-242 ms (Bhaduri) | Depends on patient |
| Window in EEG | 1-2 s | 8 ms to 10 s | 5 s |
| Points | All samples | 19 to 9,900; subsampled: 50, 100, 500 | 300, FPS |
| Complex | VR in every study that names one | - | VR |

- In what was read, none of the four H2 studies shows that H2 adds to H1. Xu's thesis says H1 loops carry most of the information.
- The 80 ms upper value assumes Cai's delay of 10 is in samples at 128 Hz.

### 4. Where our design departs from practice

| Choice | Status | Comment |
|---|---|---|
| 19 electrodes x 7 delays = 133 dimensions | **No precedent found** | High dimension alone is not new (Chung 120, Varley 124-126, Fernández up to 171). Stacking delays on a full scalp montage is. |
| 300 points in that space | **Sparse** | Bhaduri used up to 500 points in 21 dimensions; Varley 9,900 in about 125. A stability check at 500 or more points would answer this. |
| Bar lengths / median distance | **No precedent found** | Others z-score the signal or read Betti numbers at a distance percentile. Xu's result argues *for* some scale control. State it as our own choice. |
| First autocorrelation zero | Minority, with precedent | MI is more common. In slow EEG this delay gets long: 6 delays of 22-31 samples already span about 1.0-1.5 s of a 5 s window (my arithmetic from Bhaduri's values). |
| Dimension 7 per channel | High, with precedent | Same as Bhaduri and PHINN-EEG; most use 2-5. |
| 5 s windows | Long, with precedent | Same as Bhaduri. |
| Full filtration | Compatible with practice | Most do not state a limit. Altındiş truncated and found that the result depended on the limit. |
| H1 only | In line | - |
| Mean over segments only | Thinner than nearest precedent | Bhaduri also kept SD, minimum, maximum and slope. |

**What the literature would support adding**

1. An H1 Betti curve on the normalised scale, with the number of bars and its peak. This is the commonest family, and the one that separated propofol, ketamine and wakefulness in Varley 2021.
2. The first H1 landscape.
3. A per-electrode version of the same pipeline (delay clouds of dimension 7) as a sensitivity analysis. This is the peer-reviewed norm and shows which regions matter.
4. IAAFT surrogates and a spectral baseline on the same segments. These matter more than the choice of summary.
5. SD over segments beside the mean.

Keep total persistence and entropy for comparability, but do not present them as independent of the spectrum.

### 5. Weaknesses in this literature

- **Leakage.** Yan 2023 shuffled overlapping 1 s windows within subject before an 80/20 split (about 99% accuracy). Wang 2023 split fragments 70/30, and Ren 2023 assigned segments to folds at random. These figures should not be used as benchmarks. Cai 2024 does not state whether children were kept whole across folds.
- **Parameters tuned on the outcome.** Altındiş 2021 (parameter grid, many tests), Yan 2020 (best delay reported per task), Ren 2023 (window chosen by accuracy), Yamanashi 2021 (authors say parameters were adjusted for best performance and re-tuned for the second device).
- **Few spectral baselines.** Only 3 of 14 EEG studies with results compared with spectral or power-based features on the same data. The outcomes were: no added value (Bhaduri), worse within but better between subjects (Xu), better (Yamanashi, tuned parameters, one power ratio as the baseline).
- **Almost no surrogates.** Only Bhaduri 2026, a single-author preprint.
- **Small samples.** One patient (El-Yaagoubi), 6 patients (Fernández, arXiv version), two monkeys (Varley), 9 recordings (Emrani).
- **Poor reporting.** Filtration limit, number of points and normalisation are not stated in most papers.
- **Good examples to follow.** Chung 2021 (tested on three other databases), Rutkowski 2024 (leave-one-subject-out), Bhaduri 2026 (pre-registered, grouped folds, surrogates).

No study was found that applies this method to EEG after cardiac arrest. The closest clinical settings are delirium (Yamanashi 2021) and anaesthesia (Varley 2021). The search was not exhaustive, so write "we found no study", not "there is none".

## Looked at and left out

| Study | Reason |
|---|---|
| [Piangerelli 2018](https://doi.org/10.1186/s13104-018-3482-7) | Entropy feature comes from a piecewise (function) filtration, not a delay cloud |
| [Tanweer 2026](https://arxiv.org/abs/2604.11971), preprint | Sublevel persistence of 1D iEEG, no cloud |
| [Deng 2024](https://arxiv.org/abs/2409.00565), preprint | Sleep staging; no delay embedding described |
| [Eagleman 2019](https://doi.org/10.1371/journal.pone.0223921) | Delay-embedded EEG under propofol but **no persistent homology**. Its attractor-shape measure changed at delays of 4-12 ms and not at longer ones, a warning that results can depend on the delay |
| [Rutkowski 2023](https://doi.org/10.1109/EMBC40787.2023.10340508) (not read in full) | Conference paper, same group as Rutkowski 2024; abstract does not describe the cloud |

Coverage: Except for the papers in PubMed Central, the papers came to me as an automatic summary of their text, so check exact numbers before reuse. Not read in full: Xu 2025 (journal version), Fernández 2026 (published version), Bischof 2021 and Rutkowski 2023. Supplements, conference abstracts and the citation graph were not searched, and very recent preprints may be missing.

Biomedical records and PMC texts were retrieved through PubMed.
