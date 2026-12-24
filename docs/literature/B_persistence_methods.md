# B. Methodology literature: sliding-window persistence, measures, design choices

Date: 2026-12-24. Literature only; no project code or data was touched and nothing below was run on EEG.

**How sources were read.** `TEXT` = the methods/results passages that carry the claim were read in the paper's own text (arXiv PDF or PubMed Central); long papers were read by section, not cover to cover. `TOOL` = read as a fetch tool's account of the full-text page. `ABSTRACT` = abstract only. `NOT OPENED` = identifier checked against title/authors only; use as a pointer, not as evidence. Every DOI/arXiv id below was resolved with Crossref/arXiv and matched to title and first author; none is marked retracted. `[INFERENCE]` marks my reasoning, not a published statement.

## 1. Sources

| Source | Id | Read | Supports |
|---|---|---|---|
| Perea & Harer 2015, Sliding Windows and Persistence | 10.1007/s10208-014-9206-z; arXiv 1307.6188 | TEXT (sec. 6-7) | Centring + unit norm; M>=2N; window vs period; persistence lower bound; prime field; score; denoising matters |
| Perea, Deckard, Haase & Harer 2015, SW1PerS | 10.1186/s12859-015-0645-6 (PMC4537550) | TEXT | Score formula, 201 window positions, denoising, permutation test |
| Perea 2019, Topological Time Series Analysis | 10.1090/noti1869; arXiv 1812.05143 | TEXT (sec. 4-5) | Vector-valued signals are embedded by concatenation; harmonic bound; little is known beyond (quasi)periodic signals |
| Tralie & Perea 2018, (Quasi)Periodicity in Video | 10.1137/17M1150736; arXiv 1704.08382 | TEXT (sec. 3.3-3.6, tables) | PS, MPS, QPS; joint normalisation; band-pass before embedding |
| Gakhar & Perea, Quasiperiodic functions | arXiv 2103.04540 | TEXT (sec. 5, 7) | Choose d from the number of spectral peaks, tau by optimising a condition number; maxmin sampling |
| Tan et al. 2023, Selecting embedding delays | 10.1063/5.0137223; erratum 10.1063/5.0233347 (no abstract, not opened) | TOOL (part) + text search | Window neither too short nor too long; quarter period; SToPS |
| Myers, Chumley & Khasawneh 2024 | 10.1007/s44007-024-00110-4; arXiv 1905.04329 | TOOL | tau from the highest significant frequency |
| Ali et al. 2023, Survey of vectorization | 10.1109/TPAMI.2023.3308391; arXiv 2212.09703 | TOOL (whole page) | 13 vectorisations; plain statistics best |
| Barnes, Polanco & Perea 2021 | 10.3389/frai.2021.681174 (PMC8355525) | TEXT | Six vectorisations compared |
| Turkes, Montufar & Otter 2022 | arXiv 2206.10551 | TOOL + TEXT (App. F) | Long bars = holes; many short bars = geometry; density-weight noisy data |
| Bobrowski & Skraba 2023 | 10.1038/s41598-023-37842-2 (PMC10382541); arXiv 2207.03926 | TEXT, incl. sample-size tables | Universal null for death/birth; per-bar p-values |
| Hiraoka, Imoto, Kanazawa et al. | 10.3934/fods.2025008; arXiv 2404.18194 | TEXT (main results) | Diagrams unreliable with few points and high-dimensional noise |
| Damrich, Berens & Kobak | arXiv 2311.03087 | TEXT (sec. 7-8) | Euclidean Rips loses a loop in tens of dimensions; spectral distances keep it |
| Chazal et al. 2014, Subsampling methods | arXiv 1406.1901 | TEXT (sec. 4-6) | Averaged landscapes of random subsamples are stable and outlier-robust |
| Chazal & Michel 2021, Introduction to TDA | 10.3389/frai.2021.667963 (PMC8511823) | TEXT (sec. 4-6) | DTM formula and stability; confidence sets; bottleneck bootstrap |
| Anai et al., DTM-based Filtrations | arXiv 1811.04757 | TOOL (part) | Weighted-ball radius; time-series example; m not seen |
| El-Yaagoubi, Chung & Ombao 2023 | 10.3390/e25111509 (PMC10669999) | TEXT | Recommends dependence-network TDA for multichannel brain signals |
| Ravishanker & Chen 2019 | arXiv 1909.10604 | TEXT (part) | Review: tau by autocorrelation/mutual information, d by false nearest neighbours |
| Wu & Hargreaves | arXiv 1911.12082 | TOOL (part) | Alternative cloud: one point per time step in channel space, z-scored, no delays |
| Fasy et al. 2014 | 10.1214/14-AOS1252; arXiv 1303.7117 | ABSTRACT (+ account in Chazal & Michel) | Confidence sets for diagrams |
| Bubenik 2015 landscapes | arXiv 1207.6437 (JMLR 16:77-102) | NOT OPENED | formula taken from Ali et al. |
| Adams et al. 2017 images | arXiv 1507.06217 (JMLR 18(8)) | NOT OPENED | formula taken from Ali et al. |
| ATOL; template functions | arXiv 1909.13472; 10.1007/s10208-022-09567-7 (arXiv 1902.07190) | NOT OPENED | via Ali et al., Barnes et al. |
| Ravishanker & Chen 2021; Umeda 2017; Seversky et al. 2016; Gholizadeh & Zadrozny | 10.1002/wics.1548; 10.1527/tjsai.D-G72; 10.1109/CVPRW.2016.131; arXiv 1809.10745 | NOT OPENED | identifiers only |
| giotto-tda "amplitude" family | - | NOT FOUND in what was read | no formula verified |

## 2. Feature families (bars (b,d), L=d-b)

Formulas as described in Ali et al. unless stated.

| Family | Formula | Captures |
|---|---|---|
| Persistence statistics | mean, SD, median, IQR, range, 10/25/75/90th percentiles of b, d, (b+d)/2 and L; plus number of bars and entropy | whole distribution of bars |
| Total persistence | sum L | dominated by many short bars |
| Persistent entropy | E = -sum (L/S) log(L/S), S = sum L | evenness and number of bars, not loop strength |
| Entropy summary | S(t) = entropy terms summed over bars alive at t | same, by scale |
| Betti curve | beta(t) = #{b<=t<d} | bar count by scale |
| Lifespan curve | sum of L over bars alive at t | same, weighted |
| Landscape | lambda_k(t) = k-th largest of max(min(t-b, d-t),0) | lambda_1 stresses dominant bars; averages are defined |
| Silhouette | tent functions averaged with weights L^alpha | tunable long/short emphasis |
| Persistence image | Gaussian bumps at (b,L), weighted by L, integrated on pixels | smoothed diagram |
| Algebraic (Adcock-Carlsson) | sum b L, sum (dmax-d)L, sum b^2 L^4, sum (dmax-d)^2 L^4 | polynomial moments |
| Tropical | max L, top 2/3/4 sums of L, sum L, sum min(rL,b) | leading bars |
| Template / adaptive / ATOL | sum f(b,L) for tents / fitted ellipses / learned Gaussian centres | learned regions of the diagram |
| Periodicity scores | section 3 | one loop, or a torus |
| Death/birth | section 5 | scale-free prominence |

**Benchmarks**
- Ali et al.: persistence statistics best or tied on all three tasks: Outex10 0.992 (tied), Outex68 0.934 (next 0.887), SHREC14 0.947 (next 0.944), FMNIST 0.749 (next 0.747).
- Barnes et al., test accuracy: SHREC14 landscapes 0.931, adaptive templates 0.917, templates 0.916, algebraic only 0.712; MNIST templates 0.948; Protein all about 0.978-0.980 except the multi-scale kernel, 0.880. The authors decline to recommend one method.
- Both are supervised classification of images, shapes and proteins. **Neither has time series, and neither tests whether a measure is confounded by the spectrum.** They do not justify any single scalar.
- "Persistence statistics" is a vector of dozens of numbers; its win is not support for total persistence or entropy alone.
- Turkes et al.: number of holes -> longest bars; curvature -> many short 0/1-dimensional bars. Keeping only the 10 longest bars worsened curvature error (0.21 vs 0.06). They also warn against using the number of bars as the signature.
- [INFERENCE] Total persistence, entropy and bar count therefore read geometry/roughness of the cloud. A tie to slow power (our rho about -0.9) is the expected type of behaviour, not a bug.

## 3. Sliding-window embedding: definition, normalisation, scores

SW(t) = [f(t), f(t+tau), ..., f(t+M tau)], window = M tau, dimension M+1.

**Standard normalisation** (Perea & Harer; SW1PerS; Tralie & Perea eq. 17): for each point x, x -> (x - mean(x)) / ||x - mean(x)||.
- Why: reduces damping and trending and makes the method amplitude-blind (SW1PerS); removes additive linear drift and scale differences (Tralie & Perea); gives a limiting diagram that exists (Perea & Harer Thm 6.6).
- It puts the cloud on the unit sphere, so H1 persistence has a fixed ceiling sqrt(3) and scores lie in 0-1 (Rips parameter = pairwise distance).
- Division by the **median pairwise distance** was not found as a standard in any source read. [INFERENCE] It fixes scale but not amplitude drift within a segment, and it has no ceiling.
- Multichannel: Tralie & Perea subtract ONE mean over all pixels and delays and use ONE norm. Whether to centre per channel is not settled there. [INFERENCE] For EEG, z-score or centre per channel first, or channel offsets stay in the cloud.

**Scores** (mp_i = i-th longest bar)
- Perea & Harer: Score = mp_1(H1)/sqrt(3)
- SW1PerS: s = 1 - (d^n - b^m)/3^(n/2), n=m=2 used; 0 = periodic, 1 = not
- PS = mp_1(H1)/sqrt(3)
- MPS = (mp_1(H1) - mp_2(H1))/sqrt(3)
- QPS = sqrt( mp_2(H1) * mp_1(H2) / 3 )
- Field: Z/3 in Tralie & Perea; F_11 in Perea & Harer. Reason: with a strong second harmonic, F_2 can kill the main loop early (Mobius-band effect, Perea & Harer sec. 6.3). **Software defaulting to Z/2 should be changed to a prime > number of harmonics.**

**Lower bound** (Perea & Harer Thm 6.8): with M>=2N, L(M+1)tau=2pi, prime p>N,
birth <= delta*kappa_N, death >= sqrt(3)*max r_n, so mp >= sqrt(3)*max r_n - delta*kappa_N,
kappa_N = 2 sqrt(2) ||S_N f'|| / ||S_N(f - mean)||, delta = sampling gap.
- Persistence is driven by the **largest single harmonic** of a periodic signal, less a penalty for sampling gap times signal roughness.
- [INFERENCE] This predicts two of our findings: maximum persistence moves with number of points/length (through delta), and does not follow rhythm strength once power is broadband (no dominant harmonic; roughness is large).
- Perea 2019: beyond periodic and some quasiperiodic functions, "the rest of the landscape is essentially uncharted territory". There is no theorem for broadband EEG.

**Denoising.** Perea & Harer: without moving average and mean-shift results "degrade considerably". Tralie & Perea band-pass every pixel first (derivative of Gaussian; "could be replaced with any other bandpass filter").

**H2.** Justified for quasiperiodicity (T^2: two long H1 bars and one H2 bar). It means something only jointly with mp_2(H1). Gakhar & Perea used 800 maxmin points for a two- or three-frequency signal.

## 4. Window, delay, dimension

- Roundest embedding: M tau = (M/(M+1)) * period, i.e. **tau = period/(M+1)**. (Tralie & Perea eq. 22 writes pi k/L rather than 2 pi/L, allowing other multiples; their figure shows tolerance once the window exceeds half a period.)
- M >= 2 x number of harmonics. Seven delays (M=6) cover at most 3 harmonics.
- For 7 delays at 128 Hz [arithmetic]:

| Rhythm | period | best window | tau | samples |
|---|---|---|---|---|
| 2 Hz | 500 ms | 429 ms | 71 ms | 9.1 |
| 6 Hz | 167 ms | 143 ms | 24 ms | 3.0 |
| 10 Hz | 100 ms | 86 ms | 14 ms | 1.8 |
| 20 Hz | 50 ms | 43 ms | 7 ms | 0.9 |

  One delay cannot suit delta and beta together.
- Tan et al.: total window must be neither too short (redundant) nor too long (irrelevant); quarter of the dominant period is the usual heuristic for a two-coordinate embedding. SToPS picks several delays from H1 of 2-D strands of length 4 tau.
- Myers et al.: tau = f_s/(alpha f_max), alpha in [2,4], f_max = highest significant frequency. Their frequency-domain version often gave too-small delays for flows. Built for permutation entropy.
- Gakhar & Perea: d = number of prominent spectral peaks, kept as small as possible because more dimensions need more points; tau minimises the summed squared inner products between Vandermonde columns; a poor tau "can completely obscure" the torus.
- Segment length: no source gives a rule. Periodicity demonstrations cover 2-3 periods. [INFERENCE] Hold the number of cycles and the number of points per cycle fixed when comparing.

## 5. Detecting real loops, scale-free

**Bobrowski & Skraba (2023), exact**
- pi(p) = death/birth, homology degree k>=1
- l(p) = A log log pi(p) + B
- A = 1 (Rips), 1/2 (Cech)
- B = -lambda - A*Lbar, Lbar = mean over the diagram of log log pi(p), lambda = 0.5772156649... (Euler-Mascheroni)
- Null: l ~ LGumbel, F(x) = 1 - exp(-e^x), f(x) = exp(x - e^x)
- p-value = exp(-exp(l(p)))
- Signal if p-value < alpha/|dgm_k| (Bonferroni; alpha = 0.05)
- The paper says the mean of LGumbel is lambda; it is **-lambda** (checked: simulated mean -0.5772). B as printed is consistent with -lambda, so use B as printed.
- For unfinished bars the printed bound is exp(-e^(tau/b)), omitting l(.); dimensionally it should be l(tau/b). Irrelevant with a full filtration.
- Worked threshold for Rips [arithmetic]: l must exceed log log(m/alpha). For m=100 bars: 2.03, i.e. log pi at least 13.5 times the geometric mean of log pi in that diagram.

**Limits for us, important**
- These are conjectures backed by simulation, not theorems.
- Universality tests used n = 10,000 to 1,000,000 and intrinsic d of 2-5 (plus image patches, audio delay embedding at n = 50,000, 384-dim sentences). The worked p-value example used n = 1,000. We have 300.
- Stated exception: clouds with homogeneous spacing (perturbed grids, repulsive processes). **Farthest-point sampling makes spacing homogeneous on purpose** [INFERENCE], so the null probably fails on our clouds. Use random subsamples, or calibrate.
- B is estimated from the same diagram; with few bars, real loops contaminate it.
- Strongly dependent audio embedding (Delta=3, tau=7 samples) still fitted, which is encouraging.

**Other scale-free or relative statistics**
- Gap score s_m = (p_m - p_(m+1))/p_m; set to 0 if all death/birth < 1.25 (Damrich et al.). s_1 is the scale-free cousin of MPS.
- max death/birth in H1. Noise maximum grows only as (log n/log log n)^(1/k); signal as n^(1/d) (quoted in Bobrowski & Skraba). So signal and noise separate with n, and n must still be held fixed.
- Confidence band from bottleneck bootstrap or subsampling (Fasy et al.; Chazal & Michel). Described as conservative.
- SW1PerS assesses significance by permuting time points. [INFERENCE] Permutation destroys the spectrum. For our confound use **phase-randomised surrogates that keep each channel's spectrum (and cross-spectrum)**: z = (stat - mean surrogate)/SD surrogate. No source read here proposes this for persistence; it is the direct test for "only slow power".

## 6. High dimension, outliers, subsampling

- Hiraoka et al.: n fixed, d -> infinity, iid noise: Rips diagrams become unreliable, bounded bottleneck but unbounded Hausdorff error. Normalised PCA mitigates, does not cure.
- Damrich et al.: noisy circle, n = 1,000, sigma = 0.25: Euclidean Rips finds no loop for d >~ 30. DTM fell faster. Effective resistance on a symmetric kNN graph (k=100 in that figure) or diffusion distance (k=15, t=8) kept it. They tend to recommend effective resistance. No proof; on the torus spectral methods did not win.
  Our cloud is 133-dimensional with 300 points. Caveat [INFERENCE]: their noise is iid in all dimensions; EEG channels and overlapping delays are strongly correlated, so the effective dimension is far below 133. Measure it.
- DTM: d_{P_n,k/n,r}(x) = ( (1/k) sum_{j<=k} ||x - X_(j)||^r )^(1/r); it is m^(-1/r)-Lipschitz in Wasserstein distance (Chazal & Michel). Weighted filtration radius r_x(t) = (t^p - f(x)^p)^(1/p) (Anai et al.). Designed for outliers, not for high-dimensional noise.
- Averaging: for m-point **random** samples, sup-norm distance of expected landscapes <= m^(1/p) W_p(mu,nu) (Chazal et al. Thm 5). The average is outlier-robust, the "closest subsample" is not. The guarantee is for landscapes, not for averaged scalars or for farthest points.
- Farthest-point (maxmin) sampling has precedent (Gakhar & Perea) but by construction keeps extremes [INFERENCE: sensitive to artefacts].

## 7. Multivariate time series

1. **Concatenate channels x delays** (ours). Precedent: Perea 2019 for f: R -> R^k, cloud in R^{k(d+1)}; Tralie & Perea on video, SVD first (lossless there, for speed). Applied to a single shared periodic motion, after band-pass and joint normalisation.
2. **Dependence network** (El-Yaagoubi et al.): D = 1 - coherence per band, Rips on channels, landscapes, permutation test on their discrepancy. They argue delay embedding "does not make sense" for noisy series with no evident dynamical system and recommend the network. Example: ADHD vs control, 19 channels, 128 Hz; H1 significant in alpha and beta only. (Same montage and rate as ours: check whether it is the same dataset.) With 19 points H1/H2 are coarse.
3. **Channel-space cloud**, one point per time step, z-scored, no delays (Wu & Hargreaves).
4. Per-channel or per-region embedding, then summarise. No benchmark comparing these four was found.

## 8. Our design choices, weakest first, and what to test

1. **Total persistence / entropy as headline measures.** No support as rhythm or loop measures. Test: mp_1/sqrt(3), MPS, gap s_1, max log(death/birth), number of significant bars, all as z against spectrum-preserving surrogates. Pass rule: |rho| with slow-power share small, monotone in planted rhythm strength, stable to n.
2. **Broadband signal with one delay.** Theory covers a dominant period with window about equal to it. Test: band-pass (delta, theta, alpha, beta), tau = period/(M+1) per band. Caution: narrow-band filtered noise itself makes loops, so surrogates through the same filter are obligatory.
3. **Median-distance scaling instead of pointwise centring + unit norm.** Test both, per channel and joint. Largest departure from the canonical recipe and cheap to change.
4. **133 dimensions with 300 points, Euclidean.** Test: PCA to the effective rank; regional or single-electrode clouds; effective-resistance distance. More points if feasible.
5. **Farthest-point sampling.** Test: random subsamples with averaged landscapes; DTM weights as an artefact check. Required before using Bobrowski-Skraba p-values.
6. **Z/2 coefficients** (if that is what is used; not checked). Switch to Z/3 or larger. Free.
7. **H2.** Only as QPS, on band-limited few-frequency signals. Not a stand-alone broadband measure.
8. **5 s segments / number of points.** Not wrong, but must be identical across recordings; delta gets about 10 cycles at 2 Hz.
9. **Full filtration, averaging over segments**: sound. Prefer averaged landscapes, for which the stability result exists.

If no loop measure beats its surrogates, the honest reading is that broadband scalp EEG has no detectable H1 loop at this sampling, and the coherence-network route has the better published footing.

## 9. Not found / not covered
- Any benchmark of vectorisations on time series or EEG in the methods papers read.
- Any published rule for segment length, or for median-distance scaling.
- giotto-tda amplitude formulas; Umeda, Seversky, Gholizadeh & Zadrozny contents; Anai et al.'s value of m; erratum to Tan et al.
- 30 WebFetch/WebSearch calls were made (request: about 25), plus 11 arXiv PDFs and 5 PubMed Central texts.
