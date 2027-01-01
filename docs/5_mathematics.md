# 5. Mathematics

Definitions for the method as built. Homology is over the field with two elements. Bars are [b, d).

| Symbol | Meaning | Value |
|---|---|---|
| n, E | electrodes, electrode pairs | 19, 171 |
| K | sub-epochs of 2 s used in all minutes together | exactly 48 per minute |
| I_k(f) | imaginary part of the cross-spectrum of a pair in sub-epoch k at frequency f | |
| z | vector of the 171 coupling values | |
| X_m | clique complex of the m highest-ranked pairs | m = 0, ..., 171 |

## 1. Coupling

**Debiased wPLI²** (Vinck et al. 2011), for one pair, averaged over the frequencies F in 4-13 Hz:

$$z = \frac{1}{|F|}\sum_{f\in F}\frac{\left(\sum_k I_k\right)^2-\sum_k I_k^2}{\left(\sum_k |I_k|\right)^2-\sum_k I_k^2}$$

- Zero-lag mixing of sources with no lag between them gives I = 0 on average, for any reference, because a reference is a real linear map.
- z lies in [-1, 1] and can be slightly negative.
- The noise falls like 1/K for uncoupled pairs and like 1/√K for coupled pairs.
- Half-overlapping sub-epochs are not fully independent, which leaves a small positive bias.

**Surrogates.** Sub-epochs are grouped in blocks of 8. Each block b gets a sign s_b = ±1, the same for all pairs, with exactly half of them negative within each half of the recording:

$$\sum_k I_k \;\to\; \sum_b s_b \sum_{k\in b} I_k$$

This equals reversing time in half of the blocks. A stable lag cancels: its share left in a surrogate is -1/(K-1), about 0. The null hypothesis is "no consistent lagged coupling". 100 surrogates per patient.

## 2. Ranking and filtration
**Residuals.** Fitted by least squares:

$$z_{ij} = a_i + a_j + r_{ij}$$

Pairs are ranked by r, largest first. The reported `distance_corrected` version adds a term for the distance quartile of the pair. Since the electrode terms include a constant, the ranking does not change if all z are multiplied by a positive number or shifted. It therefore carries no information on the overall level of coupling.

**Filtration.** X_0 ⊂ X_1 ⊂ ... ⊂ X_171, one pair added at a time. A triangle or larger clique enters with its last pair. X_171 is a full simplex, so every loop is filled in the end and all H1 bars are finite.

**Loops and cliques** (Euler identity). With T_m triangles and Z_2(m) independent closed surfaces of triangles in X_m:

$$\beta_1(X_m) = m - n + \beta_0(X_m) - T_m + Z_2(m)$$

So the number of loops at each rank is closely tied to the number of triangles. This is why the coupling result is also shown with triangles, 4-cliques and Betti-0 in the model.

**Betti-0** follows the minimum spanning tree: each of its 18 pairs joins two components.

## 3. Measures
The first five below are the main measures (number, longest, total, spread, place); entropy and landscape area are compared with them. For n bars [b_i, d_i) with lengths l_i = d_i - b_i:

| Measure | Definition |
|---|---|
| Longest loop, coupling | max log(d_i / b_i) |
| Longest loop, signal | max l_i |
| Total persistence | Σ l_i, equal to the area under the Betti-1 curve |
| Spread of the lengths | √(Σ (l_i - l̄)² / n) |
| Place | Σ b_i / n |
| Persistent entropy | -Σ p_i log p_i, with p_i = l_i / Σ l |
| Number of loops, signal | number of bars |
| Number of loops, coupling | mean number of open loops at 5, 10, 15, 20, 25 % of the pairs |
| Landscape area | Σ l_i² / 4, equal to the area under all landscapes |

Unit of b and d: share of the 171 pairs (coupling), or the cloud's median distance (signal). No loops gives 0.

**For figures.** Image: number of loops in each cell of birth × length, without smoothing (coupling 19 × 19 cells of 9 ranks; signal 30 × 30 cells of 0.05 × 0.03). Landscape: layer k at x is the k-th largest of max(0, min(x - b_i, d_i - x)), k = 1-5. Both as data minus the mean of the surrogates.

**Loops of 5 or more electrodes** (reported). The size of a loop is the number of electrodes in the shortest cycle through the pair that opens it, among the pairs ranked before it. `coupling_longest_5plus` is max log(d_i / b_i) over loops of size 5 or more, 0 if there are none, with the same score S as below. `coupling_loop_electrodes` is the size of the longest loop of z itself.

**Coupling score.** Let φ be a measure and ε random noise with each pair's own surrogate SD. With the mean over 20 draws of ε:

$$S = \overline{\varphi(z+\varepsilon)} - \operatorname{median}_u\, \overline{\varphi(z^{(u)}+\varepsilon)}$$

## 4. Signal
**Scaling.** Each electrode: minus its median, divided by 1.4826 times its median absolute deviation, over all segments of the half.

**Delay cloud** of one electrode x with delay τ:

$$v_t = \left(x_t,\ x_{t+\tau},\ \dots,\ x_{t+6\tau}\right)\in\mathbb{R}^7$$

τ is the first zero of the autocorrelation, per electrode and half, kept between 3 and 31 samples (0.02-0.24 s). 150 points are chosen by farthest-point sampling.

**Filtration.** Vietoris-Rips: at radius ε a set of points is a simplex if all their distances are at most ε. ε grows until no loop can be left.

**Surrogates** (IAAFT, Schreiber and Schmitz): random signals with the same values and nearly the same spectrum as the segment. First up to 1 s is cut from the ends, for data and surrogate alike, so that end and start join in value and slope. The null hypothesis is "a steady linear Gaussian signal, seen through a fixed increasing function".

**Signal score:**

$$S = \operatorname{mean}_{\text{electrodes, segments}}\left[\varphi(\text{data}) - \operatorname{mean}_{2}\,\varphi(\text{surrogate})\right]$$

**Centred version** (reported): v_t is replaced by (v_t - mean v_t) / ‖v_t - mean v_t‖ before the 150 points are chosen. The surrogates are the same.

**Suppression.** With r_c(t) the peak to peak of bipolar channel c in the half second centred on t, a moment is flat if r_c < 10 µV in at least 75 % of the channels. The flat moments are widened to all of their half-second windows, and runs of at least half a second count.

## 5. Before the CPC test
Let A and B be a measure in the first and second half of the minutes, and r their correlation across patients.

- **Reliable:** 2r / (1 + r) (Spearman-Brown). Stopped if the upper end of its 95 % patient-bootstrap interval is below 0.5.
- **What is left** (reported, decides nothing): S and its two halves as normal scores of their ranks, minus their linear prediction from the normal scores of the ordinary measures. Share = variance of the rest of S, corrected for the number of measures. Repeatability = 2r / (1 + r) of the rest of the two halves. Smallest odds ratio = exp(1.3 · (√7.0 + 0.84) / √I), where 7.0 is about the likelihood ratio that the shared correction asks for (6.5-7.6 in made-up cohorts; 3.84 for a single test), with I = (free patients) · share · (1 - 0.4³ - 0.1³ - 0.5³) / 3, for 40 / 10 / 50 % in the three groups (Whitehead 1993). The factor 1.3 comes from made-up cohorts, where the formula without it was too optimistic; when the ordinary measures predict CPC very well it should be about 1.6 (document 2).
- **Measurable** (coupling): a patient is flagged "above" if the share of pairs over their surrogates' 95th percentile is itself unusual for the surrogates, and "below" likewise with the 5th. Share above minus share below ≥ 0.10.
- **Calibrated** (coupling): share of all pairs below their surrogates' 5th percentile ≤ 0.075.
- **Unique** (reported, decides nothing): 1 - R²/r. R² is the cross-validated share of the measure in one half predicted by ordinary measures from the **other** half, averaged over both directions, never below 0. The best of the predictions counts: ridge regression on values, ridge on ranks, and curved ones (trees; squares and products of the first 8 principal components). Dividing by r is right because r is the most that any predictor from the other half could explain.

## 6. CPC test
Outcome G = 1, 2, 3 for CPC 1-2, 3, 4-5. S is the measure as normal scores of its ranks.

- **Added value (each measure by itself):** proportional odds model logit P(G ≤ j) = θ_j - η. The model with sex, electrode layout, all ordinary measures (normal scores of their ranks) and their curved prediction of S is compared with the same model plus S. Likelihood ratio; p from 1000 permutations of the part of S that the model without S does not explain (Freedman-Lane), within groups of the same sex and layout. If the model cannot be fitted, p = 1. AUROC for CPC 3-5 against 1-2 from 5-fold cross-validation, repeated 3 times; its interval comes from drawing patients again with fixed predictions and is somewhat too narrow.
- **The verdict:** the five main measures of a part are tested with the same 1000 permutations of the patients, each with its own curved prediction. The verdict is positive if at least one corrected p is at most 0.05. The correction is Westfall-Young, step-down: with the likelihood ratios in falling order, the corrected p of number k is the share of permutations in which the largest ratio of the measures k to 5 is at least as large, and never smaller than the one before. Entropy and landscape area are corrected in the same way, for the two of them. The uncorrected p is shown beside it.
- **Noise taken out** (information): linear regression of G on sex, layout, S and s. Here s = Σ w_k x_k is one number, the ridge prediction of S from the ordinary measures x. The noise variance of s is estimated from the two halves, (s₁ - s₂)/2, and subtracted (errors in variables), at most 80 %. The covariance of the noise of s and of S, estimated in the same way, is subtracted too, because both come from the same minutes. The halves are first put on the scale of the whole. Noise that both halves share is not seen.
- **Trend** (interval only): S = α + βG + sex + layout + error, in SD per group step, 95 % patient bootstrap.

## References
- Vinck et al. 2011, debiased wPLI
- Perea and Harer 2015, 10.1007/s10208-014-9206-z, sliding windows and persistence
- Atienza et al. 2020, 10.1016/j.patcog.2020.107509, persistent entropy
- Schreiber and Schmitz 2000, surrogate time series
- Sizemore et al. 2018, 10.1007/s10827-017-0672-6, death divided by birth over the density of a network
- Bobrowski and Skraba 2023, 10.1038/s41598-023-37842-2, death divided by birth in clouds of points

**Extra exploratory tests** (`exploratory.py`). The same test and model for two more measures. Delta coupling loops: X also holds ten measures of the delta network (clustering, modularity, efficiency, Fiedler value, spread of links and of electrode strengths, mean coupling in four groups of distance) and the longest coupling loop. Signal loops from 10-second segments: as in the signal part, with the delay at most 62 samples (0.48 s) and at least 6 segments per half. The two p-values are corrected with Holm.
