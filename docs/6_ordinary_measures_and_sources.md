# 6. Ordinary EEG measures and their sources

## Rule for being on the list
A measure is included if at least one of these holds:
- **A. Known:** it is used in published EEG studies of cardiac arrest, coma or consciousness (or, where marked "weaker", in related EEG work).
- **B. Alternative explanation:** it could produce or change the loops without being topology (for example one lagged pair of sources, distance between electrodes, amount of data).

The list answers "does topology add to what ordinary measures already show?". It is not a search for the best predictor, so no measure on it is tested or claimed as a finding.

## Common list, used for both parts (31)

| Measures | Reason | Source |
|---|---|---|
| Amplitude | A | Tjepkema-Cloostermans 2013; Hunfeld 2024 (children) |
| Share of delta, theta, alpha, beta power (4) | A | Tjepkema-Cloostermans 2013; Kim 2022; Sitt 2014 |
| Spectral slope | A | Alnes 2021 (coma, during sounds; did not predict outcome there); Maschke 2023 |
| Spectral entropy | A | Kim 2022; Sitt 2014 |
| Permutation entropy | A | Sitt 2014; Engemann 2018; Yang 2026 |
| Kurtosis, skewness (2) | A, weaker | Raveendran 2024; Inuso 2006 (kurtosis in coma EEG) |
| Variation of amplitude | A | Tjepkema-Cloostermans 2013 ("regularity"); Ruijter 2018 (amplitude ratio) |
| Variation of band power over time | A | Engemann 2018 (variation over time was among the most informative) |
| Autocorrelation of band power | B | No direct source found. Slow changes in the EEG can shape the loops |
| Sharpness of the waves | A for sharp waves; the formula is our own | Ruijter 2015; Ghassemi 2019 |
| Suppression | A | Noirhomme 2014; Amorim 2023; Ruijter 2018 |
| Mean coupling 4-13 Hz | A | Carrasco-Gomez 2021 |
| Mean delta coupling | A | Xhepa 2026; Carrasco-Gomez 2021; Tjepkema-Cloostermans 2013 (coherence) |
| Clustering, modularity (2) | A | Kustermann 2020; Carrasco-Gomez 2021 (clustering); Rubinov & Sporns 2010 |
| Global efficiency (relative to the mean coupling) | A | Carrasco-Gomez 2021; Rubinov & Sporns 2010 |
| Algebraic connectivity (Fiedler value) | A, weaker | Bomela 2020 (EEG, seizures) |
| Spread of link strength and of electrode strength (2) | B | A few strong links or electrodes can change the order in which loops appear |
| Number of lagged pairs, and dominance of one pair (2) | B | One lagged pair of sources can make a loop of 4 electrodes (own simulation) |
| Mean coupling at four distances (4) | B | Nearby electrodes are more strongly coupled |
| Time span, recording day (2) | B | Timing of data. The value of EEG measures changes with time after arrest: Ghassemi 2019, Carrasco-Gomez 2021 |

The signal measures on this list are calculated per electrode from clean 5-second pieces and averaged over the 19 electrodes.

## Extra for the signal part (20)

| Measures | Reason | Source |
|---|---|---|
| Share of 30-45 Hz power | A | Sitt 2014 |
| Spread between electrodes of nine measures (9) | A | Engemann 2018 summarised each marker by mean and spread over electrodes |
| Size of the five main spatial patterns (5) | A, weaker | Idea of global/omega complexity, see Pei 2005 on Wackermann's method |
| Mean correlation between electrodes | A | Zubler 2016; Ghassemi 2019 |
| Mean coherence in three bands (3) | A | Carrasco-Gomez 2021; Tjepkema-Cloostermans 2013 (delta) |
| Delay used in the embedding | B | Decides the shape of the point cloud |

Total for the signal part: 31 + 20 = 51.

## Left out, and why

| Measure | Why |
|---|---|
| Recorded minutes | On the list until version 1.1.2. The analysed minutes are the same for everyone, and the recorded length can be decided by death or seizures |
| Betti-0, triangles, 4-cliques | Building blocks of topology, not ordinary EEG measures. Reported separately |
| Skewness of link strength, share of links at or below zero | No source found, and they largely repeat the spread and the mean |
| Skewness and minimum of electrode strength | No source found, and electrode strength is removed before the loops are calculated |
| Second versions of the same signal measure | The same property measured twice |
| Reactivity, periodic discharges marked by an expert | Not available in the data |
| Similarity of bursts | Most patients with bursts and long suppressions are not in the main analysis |
| Variation of the network over time (Kustermann 2020) | One-minute networks are too noisy with 19 electrodes |
| An automatic measure of repeating discharges | The one tried followed rhythms, not discharges |
| Sample entropy | The two entropies cover irregularity |

## The shorter lists
Used only for the second result beside the verdict (document 2).
- **Coupling (23):** mean coupling, mean delta coupling, coupling at four distances, the 14 signal measures, suppression, time span and day. Left out: clustering, modularity, efficiency, Fiedler value, the two spreads, number of pairs and dominance of one pair.
- **Signal (10):** amplitude, the four band shares, spectral slope, spectral entropy, suppression, time span and day.

## How many measures do other studies use?

| Study | Patients or recordings | EEG measures | How they were combined |
|---|---|---|---|
| Tjepkema-Cloostermans 2013 | 109 | 5 | one index |
| Tjepkema-Cloostermans 2017 | 283 | 9 | random forest |
| Xhepa 2026 | 77 | 12 | random forest |
| Nagaraj 2018 | 551 | 44 | selection (LASSO), random forest |
| Ghassemi 2019 | 438 | 52 | selection (elastic net), logistic regression |
| Sitt 2014 (disorders of consciousness) | 181 recordings | 92 | one by one and combined |
| Carrasco-Gomez 2021 | 594 | 816 coupling measures beside others | a prediction model |
| Engemann 2018 (disorders of consciousness) | 327 recordings | 112 (28 x 4 summaries; fewer at rest) | decision trees |
| **This study** | known after Stage 2 | **31 / 51** | all in one model |

These studies use many measures to predict. This study uses them as a control, which is a different purpose.

## Why a long list
- If an ordinary measure is missing, topology can look new when it is not.
- If the ordinary measures are noisy, the same happens. Westfall & Yarkoni 2016 show that such false claims of added value can be very common, most of all in large samples. A longer list does not solve that; the report therefore shows how repeatable the ordinary measures are and a version with their noise taken out.
- In made-up data, a short list of about 12 gave about twice as many false "added" findings as the full list (50 % against 26 %). The numbers depend on the made-up data and are not expected values for the study.
- The price is somewhat lower power.

## References
Found in PubMed. F = full text or its key passages read, S = full text through an automatic summary, A = abstract only.

- Alnes 2021 (A) https://doi.org/10.1016/j.neuroimage.2021.118638
- Amorim 2023 (A; a correction is published) https://doi.org/10.1212/WNL.0000000000207537
- Bomela 2020 (A) https://doi.org/10.1038/s41598-020-65401-6
- Carrasco-Gomez 2021 (S) https://doi.org/10.1016/j.clinph.2021.02.011
- Engemann 2018 (S) https://doi.org/10.1093/brain/awy251
- Ghassemi 2019 (F, not the supplement with the full list) https://doi.org/10.1097/CCM.0000000000003840
- Hunfeld 2024 (A) https://doi.org/10.1212/WNL.0000000000210043
- Inuso 2006 (A) https://doi.org/10.1109/IEMBS.2006.259505
- Kim 2022 (A) https://doi.org/10.1038/s41598-022-15144-3
- Kustermann 2020 (F) https://doi.org/10.1016/j.nicl.2020.102295
- Maschke 2023 (A) https://doi.org/10.1016/j.neuroimage.2023.120154
- Nagaraj 2018 (A) https://doi.org/10.1016/j.clinph.2018.10.004
- Noirhomme 2014 (A) https://doi.org/10.1177/1550059413509616
- Pei 2005 (A) https://doi.org/10.1016/j.ijpsycho.2004.12.007
- Raveendran 2024 (A) https://doi.org/10.3389/fnins.2024.1340528
- Rubinov & Sporns 2010 (A) https://doi.org/10.1016/j.neuroimage.2009.10.003
- Ruijter 2015 (A) https://doi.org/10.1111/epi.13202
- Ruijter 2018 (A) https://doi.org/10.1016/j.clinph.2018.04.745
- Sitt 2014 (S) https://doi.org/10.1093/brain/awu141
- Stefan 2018 (A) https://doi.org/10.1007/s10548-018-0643-x
- Tjepkema-Cloostermans 2013 (F) https://doi.org/10.1186/cc13078
- Tjepkema-Cloostermans 2017 (A) https://doi.org/10.1097/CCM.0000000000002412
- Westfall & Yarkoni 2016 (A) https://doi.org/10.1371/journal.pone.0152719
- Xhepa 2026 (F) https://doi.org/10.1186/s13054-026-05982-2
- Yang 2026 (A) https://doi.org/10.3390/diagnostics16172801
- Zubler 2016 (A) https://doi.org/10.1016/j.clinph.2015.08.022

Papers marked A or S must be opened before exact numbers from them are quoted in the thesis.
