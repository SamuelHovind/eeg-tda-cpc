# C. Does topology add information beyond ordinary EEG measures? Literature notes (2026-12-24)

Scope: read-only literature work. About 24 web calls plus PubMed. No code was edited; `delay.py`, `milestone1.py`
and the configs were read so that section 4 describes the design as it is.

**How each paper was read** (marked on every entry)
- FULL = own text of the paper from PubMed Central, methods and results read.
- FULL (parts) = own text from PubMed Central, but only the passages found by keyword search.
- SUMMARY = a fetch tool's account of the full text (arXiv, thesis, repository PDF). Check exact numbers in the
  paper before quoting them in the thesis.
- ABSTRACT = abstract only.

**DOI check**: all 24 journal/bioRxiv DOIs marked [ok] were looked up in Crossref; title, first author and year
match, and no retraction is recorded. arXiv items were identified on arXiv itself, not in Crossref.

---

## (a) Coma, cardiac arrest, disorders of consciousness, anaesthesia, sleep, ICU

**Not found: any study of persistent homology / TDA on EEG after cardiac arrest, in postanoxic coma or in burst
suppression.** The PubMed query (coma / cardiac arrest / postanoxic / burst suppression / unresponsive
wakefulness) AND EEG AND (persistent homology / TDA / Betti / simplicial / algebraic topology) returned 0. One web
search also found none. This is "not found in these searches", not proof that none exists. Note that Chang 2026
below was not in that query's results: the query did not include "disorders of consciousness". It came from a
broader query that did.

1. **Varley et al. 2021**, R Soc Open Sci. 10.1098/rsos.201971 [ok]. FULL.
   - Sample: 2 macaques, ECoG (124/126 channels), 24 ten-second pieces each for awake, ketamine, propofol.
   - Method: NOT delay embedding. One point = one moment in channel space, cosine distance, Rips. (Delays were used
     only for ordinal partition networks.) 0.1-200 Hz.
   - Features: longest bar, total number of H1 cycles, maximum number of cycles (peak of the Betti-1 curve).
   - Result: number of cycles 417.5 / 190.9 / 64.2 (awake / ketamine / propofol), H = 62.8, p = 2.3e-14. The
     longest bar did not differ.
   - Ordinary measures: permutation entropy and Lyapunov exponent gave the same order of states. Added value was
     not tested. No spectral comparison and no surrogates. Pieces are treated as independent (N = 2 animals).
2. **Chang et al. 2026**, Cogn Neurodyn. 10.1007/s11571-026-10567-4 [ok]. ABSTRACT (full text not available through PMC tool).
   - 33 patients with disorders of consciousness (16 UWS, 17 MCS) under general anaesthesia. EEG networks.
   - H1 maximum Betti number fell in UWS under anaesthesia (p < 0.01). Closest clinical population found, for the
     coupling route. The abstract names no comparison with spectral measures and no outcome prediction.
3. **Yamanashi et al. 2021**, Sci Rep. 10.1038/s41598-020-79391-y [ok]. FULL (supplementary methods not read).
   - Delirium in inpatients; cohorts of 274 and 206. One or two frontal channels, 0.5-20 Hz.
   - Method: delay embedding per channel, 2 s windows. Feature: area under the Betti-1 curve (= total persistence).
   - Comparison: ONE spectral ratio, power at 3 Hz / power at 10 Hz.
   - AUC 0.82 vs 0.72 and 0.84 vs 0.76 (cohort 1, p = 0.006 and 0.015), 0.78 vs 0.67 (cohort 2, p = 0.014).
   - Weak points, most of them stated by the authors: TDA parameters were adjusted for best performance and retuned
     for cohort 2; many recordings were dropped before TDA
     (results: about half usable; discussion: 60-80 % kept). No combined model, so "better than one ratio" is shown,
     "adds beyond the spectrum" is not. The supplementary methods are needed to see whether amplitude was removed.
4. **Bhaduri 2026**, arXiv 2612.11605. SUMMARY. **The most relevant study: our signal route follows its embedding.**
   - Single-author preprint, not peer reviewed; pre-registered on Zenodo.
   - 1,421 pre-awakening EEGs, 167 people, 5 datasets of the DREAM database. Fp1, C3, O1. 0.5-45 Hz, 128 Hz.
   - Delay embedding, 7 delays per channel, one joint cloud; delay per dataset = first zero of the autocorrelation;
     5 s windows, 1 s stride; Rips, up to 500 points, H1 and H2.
   - 244 features: mean, SD, min, max and slope over windows of Betti-1/Betti-2 at one radius, landscapes,
     persistent entropy, total persistence.
   - Ordinary features: 414 (relative power in six bands, catch22 per band).
   - Surrogates: multivariate IAAFT. Betti-1 7.91 in EEG vs 5.88 in surrogates; passed in 5/5 datasets, and the null
     control behaved. So loops contain something a linear Gaussian process with the same cross-spectra lacks.
   - Prediction of dream report, NREM: topology 0.58, ordinary 0.61, both 0.63. **Gain +0.013 (98.75 % CI -0.013 to
     +0.043)**. REM: gain -0.065 (-0.121 to -0.010), i.e. worse. No transfer between laboratories.
   - No split-half or test-retest reliability. No correlation of features with power reported.
5. **Takahashi, Yusuf, Bhaduri 2026 (PHINN-EEG)**, arXiv 2607.09662. SUMMARY (to character 100,000 of 118,334).
   A plan. All performance figures are projections; no real-data result. **Do not cite as evidence.**
6. **Sathyanarayana, Manjunath, Perea 2025**, J Sleep Res. 10.1111/jsr.70017 [ok]. ABSTRACT. 3,673 children, sleep
   apnoea; group differences in topological features of EEG. No comparison with spectral features in the abstract.
7. **Manjunath et al. 2026**, EMBC. 10.1109/EMBC60369.2026.11836898 [ok]. ABSTRACT. Sleep apnoea, 2,410 children for
   training, 575 for test. Raw signal, spectrogram, coherence graphs and two TDA representations compared; the best
   AUC (0.750) came from TDA. The abstract does not give the other AUCs, so the margin is unknown.
8. **Abramov et al. 2026**, Med Biol Eng Comput. 10.1007/s11517-026-03683-0 [ok]. ABSTRACT. Unsupervised stage
   boundaries in sleep and meditation EEG from tens of thousands of topological features. Authors say TDA may
   complement or outperform spectral features in some settings; shuffled epochs gave weaker boundaries.
9. **Deng et al. 2024**, arXiv 2409.00565. SUMMARY (partial). Sleep-EDF; 18 topological + 33 ordinary features, 79.8 %
   accuracy. Results for topological-only, ordinary-only and combined: not found in the part read.

## (b) Other ways to apply TDA to one EEG signal

1. **Sublevel-set (Morse) persistence of the signal itself.** Each local minimum is paired with the local maximum at
   which its component merges into an older one. Only H0 exists. Features: persistence landscape, bar lengths.
   - **Wang, Ombao, Chung 2018**, Ann Appl Stat. 10.1214/17-AOAS1119 [ok]. FULL (parts). ONE patient, 8 channels, one
     seizure. Weighted Fourier smoothing, landscapes, permutation of Fourier coefficients between phases. In
     simulations the topological test ignored shifts and scaling that changed local variance and PSD tests. On the
     real data variance and PSD differed in all channels, whereas the topological test left T3, T4 and T5 as unchanged
     between before and during the seizure (focus: left temporal). That shows different behaviour, not added predictive value.
   - **Wang et al. 2021**, J Neurosci Methods. 10.1016/j.jneumeth.2021.109324 [ok]. FULL (parts). ERPs, 19 aphasia vs 18
     controls. False positives in simulation at noise SD 2: persistence 0 %, landscape 1-4 %, variance 2-7 %, spectral
     power 36-40 % (so the spectral comparator test was badly calibrated, which flatters topology).
     Landscape differences were focal, spectral ones diffuse. No combined model.
   - **Tanweer, Subramaniyam, Khasawneh 2026**, arXiv 2604.11971. SUMMARY. iEEG, 55 patients, three states. Sublevel
     persistence after band filtering (delta to high gamma). Up to 80.0 % balanced accuracy (low gamma, channels
     reduced to one signal); all channels concatenated: at most 59.5 %, overfitted. Baselines only entropies, without
     numbers; no band power. Whether the split was by patient is unclear, and configurations were ranked on the test set.
2. **Sublevel + delay embedding with "persistence statistics".** **Chung et al. 2021**, Front Physiol.
   10.3389/fphys.2021.637684 [ok]. FULL (parts). Heart rate, not EEG. For bars (b, d): lengths L = d - b and midpoints
   M = (b + d)/2; for each the mean, SD, skewness, kurtosis, three quartiles and entropy (16 numbers). For sublevel
   sets, mean and SD of M separated sleep from wake best. Wake/sleep AUC 0.82, 0.79 and 0.70 in three external
   databases. Useful because it keeps WHERE bars lie; total persistence keeps only lengths.
3. **Band decomposition first.** **Zheng, Feng, Ekstrom 2024**, Mathematics. 10.3390/math12111727 [ok]. SUMMARY. Three
   motor/navigation EEG sets (9, 5, 19 people). Empirical mode decomposition, then instantaneous frequency and power,
   then Rips over channels in short windows. On one set 0.731 accuracy vs 0.610 for TDA of raw EEG. No band-power
   comparator, and the input itself is band power.
4. **Topology changing over time.** **El-Yaagoubi, Chung, Ombao 2024**, Front Neuroinform. 10.3389/fninf.2024.1387400
   [ok]. FULL (parts). Total persistence as a curve over windows; changes at one seizure in H0-H2. Seizure amplitude
   also rose. **Fernandez & Mateos 2026**, Chaos. 10.1063/5.0326217 [ok]. ABSTRACT. Rate of change between consecutive
   diagrams follows seizure onset and end; total persistence separates ictal from interictal.
5. **Topology per frequency (coupling route).** **El-Yaagoubi et al.**, arXiv 2401.05343. SUMMARY. 53 controls, 51 ADHD,
   19 electrodes. Rips on coherence at each frequency gives a landscape over scale AND frequency. H1 p = 0.019,
   H0 p = 0.053; no single band survived correction. No comparison with band power or mean coherence.
6. **Sublevel sets on scalp maps of band power.** Wang et al. 2017, 10.1007/978-3-319-67159-8_16. ABSTRACT; DOI from the
   PubMed record, not checked in Crossref.
7. **Cubical persistence of EEG spectrograms: not found** (one search). By construction it is a function of the
   spectrum over time, so it would need a stronger argument than the other options.

## (c) Direct comparison with spectral / ordinary features or with surrogates

1. **Xu, Drougard, Roy 2025**, J Neural Eng. 10.1088/1741-2552/add8bd [ok]. ABSTRACT for the paper; **Xu's thesis
   (2023, ISAE-SUPAERO, theses.fr/2023ESAE0008), chapter 4: SUMMARY. Key source for our problem.**
   - Three public BCI datasets. Delay embedding (thesis: dimension 4, delay 8 samples), H0-H3.
   - Paper: TDA clearly worse within subjects, comparable and sometimes better between subjects. Average persistence was the
     best topological feature, and the authors derive and show experimentally that it is linked to spectral power.
   - Thesis: the text says the persistence features may be spectral power "in the guise of" topology. **After z-scoring
     each signal, persistence-based classification fell below the chance level.** Betti numbers and persistent
     entropy do not depend on amplitude.
   - Thesis, between subjects (BCI IV 2a): persistent entropy + random forest 76.4 %, CSP 61.3 %, Riemannian 68.0 %,
     CSP + TDA 76.9 %. Within subjects CSP 80.2 %, TDA at most 65.3 %. The comparators are spatial-covariance methods.
2. **Bhaduri 2026** (see a4): the only study found with a rich spectral comparator, a combined model, a confidence
   interval AND linear surrogates. Result: nonlinear structure yes, added predictive value no.
3. **Yamanashi 2021** (a3): better than one power ratio; no combined model.
4. **Piangerelli et al. 2018**, BMC Res Notes. 10.1186/s13104-018-3482-7 [ok]. FULL (parts). CHB-MIT; persistent
   entropy AUC 97.2 % vs sample entropy 62 %, epileptic vs non-epileptic signals. No spectral or amplitude comparator.
5. **Caputi, Pidnebesna, Hlinka 2021**, NeuroImage. 10.1016/j.neuroimage.2021.118245 [ok]. SUMMARY (accepted copy).
   **Key critique for the coupling route.** Schizophrenia fMRI (90 + 90): raw connectivity 0.79, persistent homology
   0.48-0.61. Scalp EEG seizures (18 people): raw 0.89, topology up to 0.92 after cleaning, but 0.33-0.69 vs 0.78 with
   the default pipeline. Reason offered: differences lie in WHICH regions change, which homology discards.
6. **Lucas et al.**, arXiv 2412.01911. SUMMARY. Zebrafish, one electrode; total persistence, persistent entropy,
   number of bars. Large seizure effect. No numerical comparison with ordinary features, no surrogates.
7. **Clarke et al. 2026**, J Neural Eng. 10.1088/1741-2552/ae6891 [ok]. ABSTRACT. Muscle, not EEG: TDA 85 % vs
   frequency measures 68 % for contraction level. Shows that a gain over frequency measures is possible elsewhere.
8. **Adebisi, Lee, Veluvolu 2025**, IEEE TNSRE. 10.1109/TNSRE.2025.3584394 [ok]. ABSTRACT. **wPLI networks + persistent
   homology**, neuropathic pain, at least 97 % accuracy for pain vs control. Closest precedent for the coupling
   route. The abstract gives no sample size and no comparison with ordinary wPLI measures.

## (d) Reliability

- **Not found: any test-retest or split-half reliability of topological EEG features.** PubMed (11 hits, titles/
  abstracts screened) and one web search.
- Nearest: **Wang, Xian, Chen et al. 2025**, Front Hum Neurosci. 10.3389/fnhum.2025.1607941 [ok]. FULL. fMRI, 1,013
  people, two days. Delay embedding PER REGION, landscapes of 100 values, all regions concatenated (40,000 numbers).
  People were re-identified in 78 % (H0) and 72 % (H1), catch22 17 %. Sex: AUC 0.88 vs 0.80. Cognition: r 0.27 vs 0.28.
  - Not a fair contest: 40,000 vs 4,800 numbers. No ICC despite the word "reliability", no combined model, no
    spectral comparator, no surrogates. H0 was at least as reliable as H1.
- Our split-half gate would therefore be new for EEG.

## (e) Critiques: spectrum, autocorrelation, noise, non-stationarity

- **Spectrum**: Xu 2025 + thesis (above), empirical and theoretical.
- **Theory**: Perea & Harer 2014, 10.1007/s10208-014-9206-z [ok; NOT READ in this search]. From general knowledge, not from
  this search: the founding paper on sliding windows + persistence for finding periodicity. Longest bar in a delay cloud = periodicity measure.
- **Autocorrelation**: Masoomy et al. 2021, Phys Rev E. 10.1103/PhysRevE.104.034116 [ok]. ABSTRACT. In pure
  fractional Gaussian noise the Betti curves and bar-length distribution depend strongly on the Hurst exponent, i.e.
  on the spectral slope alone. (Visibility graphs, not delay clouds.) So linear noise alone generates group
  differences in homology whenever the slope differs.
- **Non-stationarity**: Matsui et al. 2026, bioRxiv preprint. 10.64898/2026.03.25.714361 [ok]. ABSTRACT. fMRI, Mapper
  (not persistent homology). Real data differ from phase-randomised surrogates mainly because of non-stationarity: a
  surrogate that keeps it reproduced the TDA result. So "beats IAAFT" does not mean "nonlinear dynamics".
- **Connectivity null models**: Stolz, Harrington, Porter 2017, Chaos. 10.1063/1.4978997 [ok]. SUMMARY of arXiv
  1605.00562. Null networks had MORE loops than the coupled oscillators; the position of a loop in the filtration
  carried information, not only its length. A loop count without a null is not interpretable.
- **Connectivity identity loss**: Caputi 2021 (above).

## (f) Averaging, variability, per-channel, per-band

| Choice | Who | Outcome |
|---|---|---|
| Mean over segments only | Yamanashi (area per 2 s window; how windows were combined is in the unread supplement) | - |
| Mean, SD, min, max, slope over windows | Bhaduri 2026 | used, but no result per summary reported |
| Change between consecutive windows | Fernandez 2026; El-Yaagoubi 2024 | follows seizures; no spectral comparison |
| Per channel, concatenated | Xu thesis; Wang 2025; Tanweer 2026 | all channels helped in Xu (63.2 vs about 58 %); overfitted in Tanweer |
| One joint cloud, all channels x delays | Bhaduri 2026 (3 channels); we (19) | no added value there |
| One joint cloud, no delays | Varley 2021 | strong anaesthesia effect, spectrum not checked |
| Band filter first | Xu thesis (65.3 vs 63.2 %); Tanweer; Zheng | small gain or no fair comparison |

---

## Answers

### 1. Is there direct evidence that delay-embedding topology adds beyond spectral features?

**No convincing evidence in EEG; the best-controlled test found none.** Bhaduri 2026 is the only study found that
puts a combined model against a rich spectral model: +0.013 AUC with an interval across zero (NREM), worse in REM.
Its limits: preprint, three electrodes, 30 s per awakening, and a weak outcome (all AUCs about 0.6), so a small true gain is not excluded.
Positive reports (Yamanashi, Piangerelli) compare against one weak feature and never test a combined model. Xu's
result between subjects (persistent entropy better than CSP and Riemannian) is real support, but the comparators
were spatial filters, not band powers. Separately, there IS evidence that loops exceed linear surrogates (5/5 datasets
in Bhaduri). That is evidence of structure beyond the cross-spectrum, not of clinical added value.

Our simulation finding (total persistence and entropy mostly restate slowness) agrees with the literature.

### 2. Which choices made topology most informative / least redundant?

Weakly supported; no study varied these factorially against spectral comparators.
- Removing amplitude is necessary, not sufficient: it removes power, but the spectral shape stays (Xu; Masoomy).
- Comparing each segment with its own surrogates is the only step that removes the spectrum by construction (Bhaduri).
- Amplitude-free summaries transferred best between people (Xu: persistent entropy).
- Keeping where bars lie, not only their lengths (Chung; Stolz).
- Keeping electrodes identifiable (Caputi; Wang 2025; Xu), at the price of many more numbers.
- Counts / whole curve rather than the single longest bar (Varley: longest bar did not differ).

### 3. What to test in simulation, ranked (19 electrodes, 5 s segments, 5-10 min)

Definitions are ours where no source is named. Every candidate goes through the existing gates (split-half
reliability, unique share). Notation: segment s, electrode c, standardised signal x.

**1. Surrogate-referenced topology.** For the present 19 x 7 cloud, T(s) = total, entropy, or the Betti-1 curve.
Draw K multivariate IAAFT surrogates of the SAME segment. E = mean over s of [T(s) - mean over k of T(s, k)]. Use the
difference first; dividing by the surrogate SD adds noise when K is small. Start with K = 10 and check K = 5 and 20.
`viking.yaml` has n_surrogates 1, too few to judge. Fix the delay from the segment and reuse it for its surrogates.
   - Why first: spectrum, cross-spectrum and amplitude distribution cancel by construction.
   - Risks: a difference of two similar numbers can be unreliable, and non-stationarity (bursts) gives a positive
     E in a purely linear signal (Matsui). Simulate exactly that: linear noise with amplitude bursts. Comparators
     must include suppression and within-segment amplitude variability.

**2. Sublevel-set persistence per electrode, amplitude removed.** Low-pass or band-limit, standardise x per segment,
pair minima and maxima (elder rule), drop the infinite bar. L = d - b, M = (b + d)/2. Summaries: coefficient of variation of L; entropy of L divided by
log(number of bars); skewness of M. Median over 19 electrodes (one number each); regional medians descriptive.
   - Why: very cheap (sorting), no embedding choices, all 19 electrodes used, established in EEG (Wang 2018; Chung 2021).
   - Expect number of bars and mean L to restate frequency; do NOT judge them. Skewness of M should be near zero for
     any linear Gaussian signal whatever its spectrum, so it is the summary least tied to slowness. (Such a signal is
     as likely as its mirror image, and mirroring turns each pair (b, d) into (-d, -b), so M is symmetric around 0.)
     This is our reasoning, untested. It must beat ordinary skewness and waveform sharpness, which are close relatives.
   - Do not use the difference between x and -x: for a one-dimensional signal the finite pairs are the same up to
     reflection, apart from edge effects.

**3. Topological variability over time.** SD over segments of T(s), and mean distance between landscapes of
consecutive segments, D = mean of ||lambda(s+1) - lambda(s)||, L2 norm. Subtract the same quantity from surrogates.
   - Why: non-stationarity is what TDA seems to pick up (Matsui), and state changes matter clinically after cardiac arrest.
   - Must beat the SD over segments of spectral slope, band powers and amplitude. With consecutive segments missing
     after artifact rejection, use only truly adjacent pairs.

**4. Band-wise embedding.** Filter to delta 1-4, theta 4-8, alpha 8-13 Hz. Per electrode, 2-3 coordinates, delay = a
quarter of the period at the band centre. Feature: longest bar / median distance, or entropy; minus surrogate.
   - Why: band power cannot enter through the mixture of bands. Tests stability of a rhythm.
   - Risk: filtered noise is itself a loop, so without the surrogate difference it is meaningless. 5 s holds only
     about 5-20 delta cycles; use 10 s for delta. Gains in the literature were small (Xu: 63.2 to 65.3 %).

**5. Spatial cloud without delays (Varley).** Points = moments as 19-number vectors, cosine distance, number of
cycles and Betti-1 curve. Take points at a fixed spacing in units of the autocorrelation time, equal number for all.
   - Without that, slow EEG yields fewer independent moments and fewer loops: slowness again. Must also beat
     microstate-like and spatial-dimension measures. Uses topography, which the present cloud mixes with delays.

**6. Coupling route: loops over frequency** (El-Yaagoubi). dwPLI at each frequency, landscape over scale x frequency.
Low rank: with 19 nodes and 5-10 min each single-frequency estimate is noisy, and no band survived correction there.

Not recommended: cubical persistence of spectrograms (function of the spectrum; no EEG study found); H2 (more
compute, and Bhaduri's 244 features including it added nothing).

**Test set for the simulation**: (i) linear Gaussian EEG with varied slope: every candidate must be flat; (ii) the
same with bursts/suppression; (iii) linear EEG with planted nonlinear waveform or phase coupling at matched
spectrum: at least one candidate must respond; (iv) varied non-stationarity. A candidate that fails (i) or responds
only in (ii) is not worth taking to the real data.

### 4. What a reviewer would attack in our design

1. **The template failed the same question.** Our embedding follows Bhaduri 2026, a non-peer-reviewed preprint whose
   own conclusion is no detectable gain over spectral features. We must state that and say why 19 electrodes, longer
   recordings and this population could differ.
2. **Judged measures are the ones we expect to be redundant.** Total persistence and entropy are judged, while the
   surrogate comparison is descriptive with one surrogate per segment. The `unique` gate will catch redundancy,
   but then the likely outcome is a predictable failure of the signal route.
3. **The delay depends on the spectrum.** It is the first zero of the autocorrelation, limited to 31 samples (0.24 s at
   128 Hz). A rhythm slower than about 1 Hz hits the limit, so very slow EEG is embedded differently. Longer delays
   also leave fewer moments (640 - 6 x delay: 622 to 454) before sampling 300. Slowness enters through the settings
   as well as the signal. Report how many patients are at the limit; test a fixed delay.
4. **133 dimensions from 300 correlated points.** Rips distances concentrate; Takens' theorem does not justify the
   state-space reading for noisy, non-stationary, multichannel EEG. Call it a "summary of recurrence", not an attractor.
5. **Entropy grows with the number of bars.** Report entropy / log(n) or n beside it.
6. **"Beats surrogates" can be non-stationarity**, above all burst suppression, sedation changes and artifacts.
7. **Averaging over segments** discards variability; averaging over electrodes in one cloud discards location. Caputi
   shows for networks that discarding location can remove the whole effect.
8. **"Unique" depends on the comparator list.** Must contain slope, band powers, amplitude, suppression, spectral
   entropy, waveform shape and THEIR variability. (The list in `milestone1.py` already names most of these.)
9. **Sedation, temperature management and ICU artifact** change slowness and loops together. Not solvable by topology.
10. **Reliability has no published benchmark** for topological EEG features; the 0.5 gate needs its own justification.

## Gaps in this search

- Xu 2025: paper paywalled, so the derivation linking persistence to power was not read; the thesis was read through
  a tool's account. **Worth getting from the university library.**
- Yamanashi supplementary methods not read (embedding dimension, delay, amplitude scaling).
- Springer paper 10.1007/s42979-023-02396-7 appeared in searches; the page failed to load. Not used.
- Citation tracking (who cites Xu 2025, Bhaduri 2026) was not done. No systematic search of IEEE or arXiv.
