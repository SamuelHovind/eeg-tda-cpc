# 2. What the program does

`python -m eegtda.study` does all of this in a fixed order. The rules are in `configs/m1_rules.yaml`, all other settings in `configs/default.yaml`.

## From EEG file to loops

| Step | What happens |
|---|---|
| **Stage 0: patients** | Keeps recordings from day 1 or 2 after the arrest with all 19 electrodes, and removes copies. Bad rows or files are left out and counted; it stops if they exceed 5 % |
| **Stage 1: clean signal** | Converts to microvolts, 128 Hz, 0.5-45 Hz, removes 50 Hz mains |
| **Stage 2: usable minutes** | Average reference. Cuts into minutes and each minute into 2-second pieces with 50 % overlap. Pieces with a dead electrode, over 500 microvolts, much muscle or much mains noise are dropped. A minute is usable if at least 85 % of its pieces are clean. Suppressed EEG is data, not noise, and is kept |
| **Recording length** | The same number of minutes for everyone: the longest that keeps 95 % of the patients who have 8 usable minutes. Chosen by the program and locked |
| **Stage 3: networks and segments** | Takes that many usable minutes, as close together as possible inside one recording. Every minute gives the same number of pieces. Calculates one coupling network per patient and band, 100 surrogate networks, clean 5-second segments, and the ordinary measures |
| **Stage 4: loops** | Finds the loops and calculates all loop measures |

Suppression is measured between neighbouring electrodes (bipolar): peak to peak under 10 microvolts within half a second, for at least half a second, as in Ruijter 2018. At least three quarters of the pairs must be suppressed (own choice).

Mains noise only removes a piece when it is above 50 microvolts; weaker noise is taken out by the filter.

## Coupling part
1. **Network.** The coupling between each of the 171 electrode pairs is the debiased squared weighted phase lag index (dwPLI²), 4-13 Hz, over all the minutes together.
2. **Ranking.** Each electrode's general strength is removed. The pairs are then ranked.
3. **Loops.** Pairs are added one at a time, strongest first, until all are connected. Loops appear and are filled in along the way. The whole sequence is used, so no threshold is chosen.
4. **Noise.** Every measure is averaged over 20 slightly shaken copies of the network.
5. **Comparison.** The patient's surrogates, which have no consistent lag, go through the same steps, and their median is subtracted.

## Signal part
1. **Segments.** Up to 20 clean segments of 5 seconds from each half of the minutes.
2. **Cloud.** One electrode at a time. Each dot is the signal now and at six later moments (7 numbers). The delay is the first zero of that electrode's autocorrelation. 150 spread-out dots are kept.
3. **Loops.** The radius around the dots grows until all loops are filled (Vietoris-Rips). Sizes are relative to the cloud's median distance.
4. **Comparison.** The same is done for 2 linear surrogates of each segment, with the same spectrum and values. Data minus surrogates, averaged over the 19 electrodes.

## The measures and their names in the reports

**Five standard measures, the same in both parts** (`coupling_...` and `signal_...`):

| Name | Meaning | Role |
|---|---|---|
| `_longest` | the most persistent loop | **main measure: gives the verdict** |
| `_total` | all loop lengths added (= area under the Betti-1 curve) | compared |
| `_entropy` | many equal loops (high) or a few dominating (low) | compared |
| `_number` | how many loops (coupling: open loops at five densities) | compared |
| `_landscape` | area under the persistence landscapes; gives long loops more weight | compared |

**Reported only** (no p-value):

| Name | Meaning |
|---|---|
| `coupling_..._distance_corrected` | longest and total with the effect of electrode distance removed as well |
| `coupling_..._theta`, `_alpha`, `_delta` | longest and total in 4-8, 8-13 and 1-4 Hz |
| `coupling_longest_single`, `coupling_loop_electrodes` | longest loop without the 20 copies; number of electrodes in it (4 is also what one pair of connected sources gives) |
| `signal_..._raw` | without subtracting the surrogates |
| `signal_all19_...` | all 19 electrodes in one cloud instead of one electrode at a time |
| `triangles`, `four_cliques`, `betti0` | the building blocks of the coupling loops |
| `mean_coupling_theta`, `_alpha`, `_delta` | ordinary mean coupling per band |

**Direction:** higher is not simply "more or better loops". In made-up networks a real ring made the longest loop longer but left the total unchanged. In the signal, real loops and bursts can move total and entropy the same way.

## Which measures go on to the CPC test (CPC is not used)

| Rule | Limit | Part |
|---|---|---|
| Reliable: the two halves of the recording agree | at least 0.5 | both |
| Measurable: more coupling than the surrogates | at least 10 percentage points more patients above than below | coupling |
| Calibrated: the surrogates fit the data | at most 7.5 % of pairs below the surrogates' 5th percentile | coupling |

Judged in patients suppressed less than half of the time. "Reliable" means stable within the minutes used, not from day to day. The report also shows **unique**: the share of the repeatable part that the ordinary measures cannot predict. It decides nothing; values under about 0.2 mean little.

**Ordinary measures:** 32 for coupling and 52 for signal. The full list with sources is in document 6. The report shows how repeatable they are, because that decides how far an "adds" can be trusted (document 3).

## The CPC test (`--cpc`, once)

| Analysis | For | Result |
|---|---|---|
| **Added value over all ordinary measures** | the main measure of each part | p-value, odds ratio, AUROC. **This is the verdict** |
| The same | the other four measures | p-values corrected among themselves (Holm): **exploratory** |
| The same with the noise of the ordinary measures taken out | main | information beside the verdict |
| The same with the building blocks added | main, coupling | odds ratio with interval |
| The same with the heavily suppressed patients included | main | odds ratio with interval |
| Median, quartiles, trend and AUROC per CPC group | every measure | intervals, no p-value |
| Betti-1 curves per CPC group | both parts | for figures |

Sex and electrode layout are in every model. A group needs at least 20 patients with the measure; with fewer patients with CPC 3, they are joined with CPC 4-5.

**How to read the verdict:**

| Text | Meaning |
|---|---|
| ADDS to ordinary measures | shown at the 5 % level |
| NETWORK STRUCTURE ADDS ...; not shown for loops specifically | not shown beyond triangles, 4-cliques and Betti-0 |
| ADDS ..., POSSIBLY BECAUSE OF BURSTS | the signal measure is not shown to be repeatable in patients with little suppression |
| Also shown when the noise ... is taken out | the finding holds up when the ordinary measures are allowed to be noisy |
| More precise ordinary measures might explain it | it does not hold up there. This does not mean that it is false: the check often misses real effects |
| NOT SHOWN | no evidence of added value. This is not proof that there is none |
| NOT TESTED | the measure did not go on; the reason is given |

There are two verdicts, each at the 5 % level. The chance that at least one is false by accident is therefore about 10 %.

**The feasibility table** has one line per measure and part, with a short reading:

| Reading | Meaning |
|---|---|
| not repeatable enough, coupling not measurable, ... | the method does not work well enough on these recordings |
| no clear relation with CPC | it can be measured, but is not seen to follow the outcome |
| follows CPC, not shown to add | it works, but ordinary EEG may already show the same |
| adds / adds (exploratory) | something beyond the ordinary measures |

A **trend** across the CPC groups is not the answer to the study question: an ordinary measure that the loops follow would give the same trend.

## Files to read
All in `results/export/study/`: `summary.txt` (start here), `data_use.txt`, `milestone1.json` and `cpc_test.json` (all details), `cohort_flow.csv` (patients per step and CPC group; the only place where losses per group are shown) and `settings.json`. In every file "<5" is a count of 1-4 and "*" or "up to N" hides a number that would give such a count away.
