# 2. What the program does

`python -m eegtda.study` does all of this in a fixed order. The rules are in `configs/m1_rules.yaml`, all other settings in `configs/default.yaml`.

## From EEG file to loops

| Step | What happens |
|---|---|
| **Stage 0: patients** | Keeps recordings from day 1 or 2 after the arrest with all 19 electrodes, and removes copies. Bad rows or files are left out and counted; it stops if they exceed 5 % |
| **Stage 1: clean signal** | Converts to microvolts, 128 Hz, 0.5-45 Hz, removes 50 Hz mains |
| **Stage 2: usable minutes** | Average reference. Cuts into minutes and each minute into 2-second pieces with 50 % overlap. Pieces with a dead electrode, over 500 microvolts, much muscle or much mains noise are dropped. A minute is usable if at least 85 % of its pieces are clean. Suppressed EEG is data, not noise, and is kept |
| **Recording length** | The same number of minutes for everyone: the longest that keeps 95 % of the patients who have 8 usable minutes. Chosen by the program and locked |
| **Stage 3: networks and segments** | Takes that many usable minutes, as close together as possible inside one recording. Every minute gives the same number of pieces. Calculates one coupling network per patient and band, 100 surrogate networks, clean segments of 5 and 10 seconds, and the ordinary measures |
| **Stage 4: loops** | Finds the loops and calculates all loop measures |

Suppression is measured between neighbouring electrodes (bipolar): peak to peak under 10 microvolts within half a second, for at least half a second, as in Ruijter 2018. The whole flat stretch counts; until version 1.1.0 its first and last quarter of a second did not, so stretches under about 1 second were missed. At least three quarters of the pairs must be suppressed (own choice).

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

**Seven measures, the same in both parts** (`coupling_...` and `signal_...`). The first five describe different sides of what a persistence image or landscape shows:

| Name | Meaning | Role |
|---|---|---|
| `_number` | how many loops (coupling: open loops at five densities) | **main** |
| `_longest` | the most persistent loop | **main** |
| `_total` | all loop lengths added (= area under the Betti-1 curve) | **main** |
| `_spread` | how different the loop lengths are (standard deviation): high when a few are long and the rest short | **main** |
| `_place` | when the loops open, on average. Coupling: share of the links in place; signal: radius. High = late | **main** |
| `_entropy` | many equal loops (high) or a few dominating (low) | compared |
| `_landscape` | area under the persistence landscapes; gives long loops more weight | compared |

The five main measures give the verdict of their part together (see the CPC test).

**Reported only** (no p-value):

| Name | Meaning |
|---|---|
| `coupling_..._distance_corrected` | longest and total with the effect of electrode distance removed as well |
| `coupling_..._theta`, `_alpha`, `_delta` | longest and total in 4-8, 8-13 and 1-4 Hz |
| `coupling_longest_5plus` | the longest loop among those with 5 or more electrodes. It was meant to leave out the loop of 4 that one pair of connected sources gives, but it does not tell a ring from a pair when the sources lie inside the head (document 3). It cannot see a true ring of 4 |
| `coupling_longest_single`, `coupling_loop_electrodes` | longest loop without the 20 copies; number of electrodes in it (4 is also what one pair of connected sources gives) |
| `signal_longest_centred`, `signal_total_centred` | every dot is centred and scaled to length 1 first, as in Perea and Harer 2015, so only the shape of the wave counts |
| `signal_longest_10s` | the longest loop from 10-second segments, with a delay up to 0.48 s. Used in an extra exploratory test |
| `signal_..._raw` | without subtracting the surrogates |
| `signal_all19_...` | all 19 electrodes in one cloud instead of one electrode at a time |
| `triangles`, `four_cliques`, `betti0` | the building blocks of the coupling loops |
| `mean_coupling_theta`, `_alpha`, `_delta` | ordinary mean coupling per band |

**Groups of patients, described only** (share of patients, for everyone and per CPC group; small groups are hidden and shares per CPC group are rounded to 5 %):

| Group | Meaning |
|---|---|
| Electrodes in the longest coupling loop: 4 / 5 / 6 or more | 4 is also what one pair of connected sources gives. The share of 4 in the surrogates is shown beside it |
| Above / below own surrogates, for `coupling_longest` and `coupling_longest_5plus` | the patient's value is among the highest or lowest 5 % of the patient's own surrogates. By chance about 5 % of patients are above and 5 % below |

**Direction:** higher is not simply "more or better loops". In made-up networks a real ring made the longest loop longer but left the total unchanged. In the signal, real loops and bursts can move total and entropy the same way.

## Which measures go on to the CPC test (CPC is not used)

| Rule | Limit | Part |
|---|---|---|
| Reliable: the two halves of the recording agree | stopped only if the whole 95 % interval is below 0.5. A value under 0.5 is labelled "low repeatability" | both |
| Measurable: more coupling than the surrogates | at least 10 percentage points more patients above than below | coupling |
| Calibrated: the surrogates fit the data | at most 7.5 % of pairs below the surrogates' 5th percentile | coupling |

Judged in patients suppressed less than half of the time. "Reliable" means stable within the minutes used, not from day to day. The report also shows **unique**: the share of the repeatable part that the ordinary measures cannot predict. It decides nothing; values under about 0.2 mean little.

**What is left** (each main measure, on ranks as in the CPC test): the share of the differences between patients that the ordinary measures do not explain, how repeatable that rest is, and the odds ratio per SD that can about be found with this many patients (80 % chance), with the price of the shared correction included. It is known before the CPC test. If little is left, or the rest repeats poorly, "not shown" is likely even if loops matter.

**Ordinary measures:** 31 for coupling and 51 for signal. The full list with sources is in document 6. The report shows how repeatable they are, because that decides how far an "adds" can be trusted (document 3).

## The CPC test (`--cpc`, once)

| Analysis | For | Result |
|---|---|---|
| **Added value over all ordinary measures** | the five main measures of each part, one at a time | odds ratio, AUROC, p-value by itself, and **p-value corrected for testing five (Westfall-Young). The corrected one gives the verdict** |
| The same | entropy and landscape | p-value by itself, and corrected for testing two: **exploratory** |
| The same with the noise of the ordinary measures taken out | each main measure | information beside the verdict |
| The same with the building blocks added | each main measure, coupling | odds ratio with interval |
| The same with the heavily suppressed patients included | each main measure | odds ratio with interval |
| The same only in patients suppressed under 5 % of the time | each main measure, signal | odds ratio with interval. Shows whether bursts may explain a finding |
| The same with fewer ordinary measures: without the network pattern (coupling, 23 left) or without wave shape, network and spatial measures (signal, 10 left) | each main measure | odds ratio with interval, **cannot change the verdict** |
| Median, quartiles, trend and AUROC per CPC group | every measure | intervals, no p-value |
| Loop size, and above / below own surrogates, per CPC group | coupling | shares, no p-value |
| Mean Betti-1 curve, persistence image and landscape per CPC group | both parts | for figures, no test |

Sex and electrode layout are in every model. A group needs at least 20 patients with the measure; with fewer patients with CPC 3, they are joined with CPC 4-5.

**How to read the verdict:**

| Text | Meaning |
|---|---|
| LOOPS ADD to ordinary measures, through: ... | at least one of the five has a corrected p of at most 0.05. The names say which |
| NETWORK STRUCTURE ADDS ..., through: ...; not shown for loops specifically | none of the named ones is shown beyond triangles, 4-cliques and Betti-0 |
| Also shown when the noise ... is taken out | the finding holds up when the ordinary measures are allowed to be noisy |
| Not shown when the noise ... is taken out | it does not hold up there. This is not evidence against it: the check misses many real effects |
| Low repeatability: ... | the repeatability of these is under 0.5. The p-value is still valid, but the effect looks smaller than it is |
| NOT SHOWN | no evidence that any of the five adds to the list. It is not proof that there is none, and does not mean that loops are unrelated to CPC |
| the model could not be fitted | no result. Do not read it as "not shown" |
| NOT TESTED | none of the five went on; the reasons are given. If only some did not, they are named and the others share the correction |

**Rules for reading, fixed before the CPC test:**

| Result | Read it as |
|---|---|
| Size of effect that can be found | a limit of the study, not a limit for what matters. Smaller effects are also of interest, but are often missed. Three things set the limit: how repeatable the measure is, how much of it is left after the ordinary measures, and how well the ordinary measures alone predict CPC. With about 350 patients only odds ratios of about 1.7 or more per SD are found reliably (80 % of made-up cohorts), and about 2.0 or more if the ordinary measures alone predict CPC very well. This applies to all the measures |
| Smallest odds ratio printed in `summary.txt` | about what is found in 80 % of made-up cohorts. From version 1.1.5 the correction (power 1.3) is included; do not add it again. If the ordinary measures alone predict CPC very well (AUROC near 0.9), it is still too low: 1.7 is then about 1.9 |
| p-value and interval disagree | the p-value decides. The interval left out 1 while p was over 0.05 in up to 19 % of made-up cohorts |
| One measure is named, another is not | the named one is supported. That the other is not named says nothing against it |
| Only `_place` is named | when the loops form follows CPC, not how many or how long they are. Do not write that loops are stronger or weaker |
| p by itself at most 0.05, corrected above | not shown. Do not report it as a finding |
| NOT SHOWN | undecided, whatever the interval is. It never means that relevant effects are unlikely. Report the odds ratio with its interval: it shows about which effect sizes fit the data |
| NETWORK STRUCTURE ADDS; not shown for loops specifically | something adds; whether it is loops or their building blocks is undecided. It is not evidence against loops |
| Clear only with fewer ordinary measures | the measure follows CPC, but is not shown to say more than clustering and similar measures (coupling) or wave shape (signal). It is not a finding about loops: in made-up cohorts this line gave loops false credit in 11-61 % |
| Signal LOOPS ADD, but the odds ratio is near 1 in patients with little suppression | bursts may explain it. Do not read this line at all with fewer than 250 such patients: with 130, a true odds ratio of 1.73 was shown as 3.21, and 45 % of the models could not be fitted |
| LOOPS ADD | the arrangement of coupling, or the shape of the signal, holds information that is not in the list. Not that loops, rings or circuits were detected |
| Any odds ratio | is per SD of the whole measure, not of what is left after the ordinary ones, so do not compare the two parts directly. Probably too large, and its interval too narrow, because there are many ordinary measures. In the worst case (250 patients, 51 measures) a true 1.73 was shown as about 2.6 |
| A reported measure or group looks strong | an idea for a later study. It cannot change or rescue a verdict |
| `coupling_longest` follows CPC but `coupling_longest_5plus` does not | nothing about where the finding comes from. Pairs, chains, stars and rings of sources all gave this pattern in made-up EEG |

The test only sees relations that rise or fall steadily with CPC. A measure that is highest or lowest in CPC 3 is mostly missed, so look at the group medians too.

There are two verdicts, each at the 5 % level, because the five measures of a part share one correction. The chance that at least one is false by accident is therefore about 10 %. Write this beside the verdicts. Noisy ordinary measures make it higher.

**Changed on 30 December 2026, before the CPC test.** Until then the table had a "smallest effect of interest", an odds ratio of 1.5 per SD (0.67 in the other direction), and "not shown" with an interval inside those limits was to be read as "effects of interest are unlikely". The limit was a suggested value without a clinical basis. It was in the rules of 29 December, but was never chosen as a limit for what matters. It was taken out because smaller effects are also of interest: large odds ratios are what this study can detect, not the smallest that matter. The tests, the verdicts, the code and the settings are the same.

**Two extra exploratory tests.** Part of the program from version 1.1.5; a separate script before that. They were chosen, and their rules fixed, on 29 December 2026, before any CPC result. On 30 December 2026 both were kept, after the part without CPC had been run.

| Test | Measure | Adjusted for, besides sex and electrode layout |
|---|---|---|
| Delta coupling loops | `coupling_longest_delta`, 1-3.75 Hz | the 31 ordinary measures of the coupling part, ten ordinary measures of the delta network, and the longest coupling loop |
| Signal loops from 10-second pieces | the longest signal loop, with a delay up to 0.48 s (the study: 5 s and 0.24 s) | the 51 ordinary measures of the signal part |

The patients and the test are as in the study. The two p-values are corrected with Holm, apart from the Westfall-Young corrections above. Corrected p at most 0.05 is read as "may add (exploratory)", otherwise "not shown", with the same meaning as above. **Both are reported whatever they show, and neither can change a verdict.**

**Checks before the CPC test.** Section 3 of `data_use.txt`, made at the end of part 1 without CPC:

| Count | Rule |
|---|---|
| Weak EEG left out as suppressed, or flat EEG hidden by fast noise | over about 5 % of patients: report it, and give the result with the heavily suppressed patients included equal weight |
| Patients suppressed under 5 % | under 250: do not read the line for patients with little suppression |
| Steady lag | if many patients are low, "not shown" for coupling says little |

None of them changes the verdict or who is analysed.

**The feasibility table** has one line per measure and part, with a short reading:

| Reading | Meaning |
|---|---|
| not repeatable enough, coupling not measurable, ... | the method does not work well enough on these recordings |
| no clear relation with CPC | it can be measured, but is not seen to follow the outcome |
| follows CPC, not shown to add | it works, but ordinary EEG may already show the same |
| adds (main) / adds (exploratory) | something beyond the ordinary measures |

A **trend** across the CPC groups is not the answer to the study question: an ordinary measure that the loops follow would give the same trend.

## Files to read
All in `results/export/study/`: `summary.txt` (start here), `data_use.txt`, `milestone1.json` and `cpc_test.json` (all details), `cohort_flow.csv` (patients per step and CPC group; the only place where losses per group are shown) and `settings.json`. In every file "<5" is a count of 1-4 and "*" or "up to N" hides a number that would give such a count away.

**Other minutes and days.** Section 4 of `data_use.txt` counts how many patients another recording length, or other days, would give. Rounded to 5. They describe the data and are not used for anything.
