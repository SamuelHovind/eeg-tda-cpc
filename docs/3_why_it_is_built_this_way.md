# 3. Why it is built this way

**About the evidence:** the numbers come from own simulations with made-up patients, or from the literature where stated. No simulation looks like real coma EEG. They can show that a method fails or that one choice is better than another in that situation. They cannot show what to expect in patients.

## Overall design

| Choice | Reason |
|---|---|
| The question is about added information, not prediction | Topological measures often follow ordinary ones, such as how slow the EEG is. A difference between CPC groups alone would not show that topology adds anything |
| Only "added value" has a p-value | It is the study question. The trend is shown with intervals only |
| Measures are selected without CPC | The CPC test then stays valid, and all patients can be used at once |
| Two parts with separate verdicts | They look at different things. One must not rescue the other |
| Five main measures per part with one shared correction | Chosen by Sam on 1 January 2027, before any CPC result. One measure sees only one side of the loops. Number, longest, total, spread and place hold what a persistence image or landscape shows. In made-up patients (407 for coupling, 300 for signal, odds ratio 1.5 per SD) an effect was found in 62 / 52 / 45 % (coupling with sources inside the head / coupling that only falls with distance / signal), averaged over nine kinds of effect; the longest loop alone in 45 / 32 / 28 %. Four of the nine kinds were among the five measures, which favours them. The price: an effect on the longest loop or the total alone is found 7-15 percentage points less often than with only those two. Without a shared correction, five measures would give far more than 5 % false findings |
| The whole image or landscape is not tested | Reduced to its main patterns and tested as one, it was found in only 38 / 30 / 20 % (image) and 53 / 33 / 22 % (landscape). About 400 patients are too few for so many numbers. The mean image and landscape per CPC group are drawn instead |
| Entropy and landscape area stay as exploratory measures | They are common in published studies, and close to the total (coupling: rank correlation 0.72-0.98) |
| Every measure is reported | Nothing is hidden |
| "Unique" is reported but is no requirement | Its value depends on the list, falls with better ordinary measures and is unreliable with few patients. The CPC test already asks the same question directly. It is shown to help reading |
| The same minutes and the same number of pieces for every patient | Estimation noise pulls the measures towards zero, so unequal amounts of data would look like differences between patients |
| Minutes close together in one recording | Pooling assumes a stable direction of the lag. Spread-out minutes would also make the time span depend on recording length, which may depend on outcome |
| Days 1-2 | Only whole days since the arrest are known. Days 1-2 always contain the 24-48 hour period |
| Only recordings with all 19 electrodes | No guessing of missing electrodes, and the same network for everyone |
| Patients suppressed half of the time or more are not judged | Suppression is a real finding, but in heavily suppressed EEG the coupling is mainly noise. In made-up EEG this held from about 80 % suppression, so the limit of 50 % is on the strict side. It cost 0-8 percentage points of power. The result with them included is shown beside the main one |

## Coupling part

| Choice | Reason |
|---|---|
| dwPLI² | Ignores zero-lag coupling, which one source seen by several electrodes creates. Debiased, so it does not grow with little data |
| 4-13 Hz | More independent samples per minute than slower bands, so less noise. Delta, theta and alpha are reported separately |
| 2-second pieces, 50 % overlap | Overlap reduces the noise. The bias it adds is small for ordinary EEG |
| One network from all minutes | One minute is too noisy, and a stable ring can hide in the surrogates of a single minute |
| Surrogates flip the sign of whole blocks, the same for all pairs, exactly half of them | Removes a consistent lag but keeps the noise pattern between pairs. Separate signs per pair gave wrong results when one source reaches many electrodes |
| Electrode strength removed before ranking | One strong electrode otherwise decides the order, and such networks have almost no loops |
| Distance **not** removed for the main version | Removing it also removes rings of neighbouring electrodes: in simulations a ring around the rim was found in 5 % of the runs with the correction and in 45 % without. The price is that coupling that only falls with distance can give some loops. Mean coupling at four distances is therefore on the ordinary list, and the corrected version is reported |
| Every edge rank, no threshold | Results at one density depend on the density chosen. Loops formed late, among weak links, can be pure noise (Blevins 2021); the longest loop is measured as death divided by birth, which gives those little weight |
| 20 shaken copies | One chance connection can fill a loop; averaging makes the measures more repeatable |
| Longest loop as death divided by birth, one of the five main measures | It gives loops among weak links little weight. Until version 1.1.5 it was the only main measure of this part. An older reason, that total gave false "adds" in 21-33 % when coupling only depended on distance, was **not** repeated in new made-up patients (2-8 %, longest 2-13 %). **No measure tells a ring:** with connected sources inside the head, planted rings were found no more often than chance by any of the five older measures |
| Loops of 5 or more electrodes are reported beside the longest loop | Zero-lag mixing turns one pair of connected sources into a loop of 4 electrodes. In made-up networks the longest loop hardly told such a pair from a ring (AUROC 0.64, and 0.52 with weaker coupling); with 5 or more electrodes it was 0.98 and 0.70. A pair still came out above its surrogates in 18-38 % of the runs, against 87-92 % for all loops, and often below. **With sources inside the head this fails:** AUROC 0.45-0.49, which is chance. It was added after the main measure was fixed, so it is described without a p-value |

## Signal part

| Choice | Reason |
|---|---|
| One electrode at a time | The peer-reviewed EEG studies found that use delays and several electrodes do this. It was **not** shown to find more than other designs |
| 7 delays, first zero of the autocorrelation | Common practice. 5 or 9 delays gave nearly the same order of patients for total and entropy |
| Minus linear surrogates | Without subtraction the measures mostly follow the share of slow activity |
| Ends of the segment matched, one surrogate per electrode | Otherwise a jump at the seam looks like fast activity. The rule is the one of Schreiber and Schmitz (first against last value, and first against last step, on the same scale). Weighting the step more, or 100 rounds instead of 15, did not make the remainder in linear signals smaller |
| Longest loop, one of the five main measures | It is the usual measure for repeating patterns (Perea and Harer 2015; Turkeš 2022), and hardly follows the total here (rank correlation -0.13). The part does not follow Perea and Harer fully: they centre and scale every dot and match the window to the period. An older reason, that it was the most repeatable, was **not** repeated in new made-up patients (0.79, the others 0.65-0.94). It depends more on segment length and delay than total and entropy do. These settings are fixed |
| No further tuning | A low-pass filter, a window matched to the rhythm, a smoothed cloud, 8 surrogates and 10-second pieces were tried in made-up signals. None made loops add more to the ordinary measures |
| Centred dots only reported | In made-up signals centring found repeating discharges better (AUROC 0.76 against 0.10 at moderate strength) but strong rhythms worse (0.73 against 0.98), and it rose with bursts |
| One delay per electrode | Simple, but it follows the slowest activity: a weak 10 Hz rhythm under steep slow EEG was invisible (0.51) and visible in its own band (0.90). Separate bands are for a later version |
| Betti-2 not calculated | Much slower, with no sign that it shows more than Betti-1 here |
| Not called an "attractor" | Takens' theorem needs a long, noise-free, deterministic signal. EEG segments are not that |

## Ordinary measures and the test

| Choice | Reason |
|---|---|
| A long list (31 / 51), each with a reason | If an ordinary measure is missing, topology can look new when it is not. In made-up data a list of about 12 gave about twice as many false findings. See document 6 |
| All of them enter the model directly | Reduced to components holding 90 % of the variance, small differences between similar measures were lost, and the loops got the credit: 33-81 % false "adds" in a hard case, against 2-10 % with all measures. Shrinking them (ridge) mostly lowered the power and did not separate true from false effects better. A list of 52 cost 4-5 percentage points of power against 32 at 350 patients, and 4-9 at 250 |
| A second result with fewer ordinary measures, without a p-value | The long list takes away much of a true loop effect: in two sets of made-up networks loops were found in 73 % instead of 97 %, and in 19 % instead of 68 %. Without the network measures, loops got false credit in 11-61 % when CPC followed clustering or similar. So the long list gives the verdict and the short one is shown beside it |
| What is left of each main measure is reported before the CPC test | In made-up networks 65 % of the differences were left, but their repeatability fell from 0.52 to 0.31. Then only large effects can be found |
| Westfall-Young correction, for the five main measures and apart for the two exploratory ones | Many of them are close to each other, and Holm counts each as a separate chance. In made-up cohorts with the four exploratory measures of version 1.1.4, Holm gave a corrected p of 1.000 in 65 % of the tests without effect, Westfall-Young in about 5 %. When all four held a true effect, at least one was found in 92 % against 82 %. With the five main measures of version 1.2.0, 300 made-up studies where the loops held nothing gave at least one false finding in 6 of 150 (coupling) and 10 of 150 (signal), together 5 %. Without the correction it was 23 % and 18 %. The uncorrected p-value is shown beside it, for description only |
| Recorded minutes are not on the list | Every patient gives the same number of analysed minutes. The recorded length can be decided by death or seizures, and adjusting for it could then hide or create an effect |
| Ranks instead of raw values | One extreme patient cannot decide the result |
| A curved prediction of the measure is added to the ordinary model | Otherwise a curved relation with an ordinary measure looks like new information |
| Triangles, 4-cliques and Betti-0 kept apart | They are what the loops are made of, not ordinary EEG measures. Whether loops add to them is shown separately |
| Noise-corrected version beside the main result, not a requirement | Two noisy measures of the same thing can both seem to add (Westfall & Yarkoni 2016). As a requirement it removed most real ring effects in made-up networks (33 -> 7 % found; measured before version 1.1.2), so it is information. See the table below |
| The noise that loops and ordinary measures share is taken out as well | Both come from the same minutes. Without this, the check gave p under 0.05 in 28-45 % of made-up cohorts with strongly shared noise and no own information; with it 3-12 %, and real effects were still found in 85-98 % |
| Sex and electrode layout in the model | Differences between recording set-ups could otherwise look like an effect |
| Stopped only if the repeatability is clearly below 0.5 | With a strict limit, 85 % of the measures with a true value of 0.44 and half of those with 0.50 were stopped (350 patients), without fewer false "adds". Now it is about 20 % and 2 % |
| No label for bursts in the verdict | The old rule caught only 25 % of the findings that came from bursts, and labelled 22-34 % of the true ones when the repeatability was about 0.55. The odds ratio in patients with little suppression is shown instead |
| Check of the whole test (made-up cohorts of 350 patients) | With loops that hold nothing new about CPC, "adds" was shown in 3-5 % of 100 cohorts, as it should be. With clear own information (half of the measure, strongly related to CPC) it was found in 28 and 29 of 30. Real effects may be much weaker |

## How far the test can be trusted

All numbers are from made-up patients and only show what can happen.

**False "adds"** (5 % is what chance gives):

| Situation | False "adds" |
|---|---|
| Ordinary measures repeatable at about 0.9 | 4-13 % |
| Ordinary measures repeatable at about 0.7 | 23-42 % |
| Coupling that only depends on distance | 2-13 % |

The first two are why the report shows how repeatable the ordinary measures are. **If that is low, an "adds" must be read with caution**, above all when the noise-corrected version does not support it.

**Real effects are often missed.** With about 400 patients and one main measure, an odds ratio of 1.5 per SD was found in roughly 50-75 % of the runs and 1.2 in 15-25 %. With five measures and a shared correction a single measure must be stronger to be found: where the limit was 1.57 for one measure, it is about 1.75 for one of five. "Not shown" is therefore undecided. Smaller effects also matter, but this study often misses them (document 2).

**Ordinary network measures already hold much of what loops show.** In made-up networks, clustering, modularity and similar measures explained 59-72 % of the strength of a ring. If CPC follows the strength of rings, loops add little; if it follows their pattern, they add more (38 % against 84 % found). In made-up signals with a strong rhythm, the ordinary measures explained 72 % of the differences in how loop-like it was. "Not shown" is therefore the likely result of the signal part, even if there are loops.

**Not covered:** if CPC follows ordinary EEG in a curved way, false "adds" can still occur (26-36 % in an extreme case).

## How to read the results

- **A coupling loop is not a brain circuit.** One pair of lagged sources can make a 4-electrode loop on the scalp, and this gave a repeatable and "unique" result in made-up patients. The measures describe how coupling is arranged between electrodes. Do not present the electrodes in one patient's loop as a finding: they matched a planted ring exactly in only 13-34 % of made-up cases.
- **The coupling surrogates test for lagged coupling, not for loops.** They have none, so a star or a group of coupled electrodes can also differ from them. Write "the arrangement of coupling differs from the same recording without a consistent lag", not "loops were detected".
- **The coupling measures are not evidence of nonlinear dynamics.** They are calculated from linear coupling.
- **A signal measure that differs from its surrogates** means "not a steady linear signal". The score is highest for strong, smooth, steady rhythms. Repeating discharges and electrode pops can move it up **or down**, so "not shown" says nothing about discharges. In purely linear signals a small remainder is left, enough to be repeatable (0.7). For the longest loop it mainly follows the slope of the spectrum, which is an ordinary measure, and less the width of the rhythm.
- **A loop between brain sources can be missed.** When CPC followed such a loop in made-up EEG (odds ratio 2), the test found it no more often than chance.
- **"Adds" means "not contained in this list",** not "new to medicine" and not "useful for prognosis".

## What was considered and rejected

| Idea | Why not |
|---|---|
| One cloud of brain states per patient | Needs hours of EEG. The median patient has 20 minutes |
| Loop measures at one fixed threshold | Depends on the threshold; replaced by the whole sequence |
| Fp1, C3 and O1 only, or averages of a few electrodes | No reason to prefer three electrodes; a loose one counts for a third |
| Detecting "rings" in the brain | Not possible from 19 scalp electrodes, see above |
| Hodge cyclic fraction, direction tests, removing clusters | Did not separate rings from other coupling |
| Persistent Laplacian, graph curvature | Repeats triangle sharing, modularity and other network measures |
| Loops in spectrograms | Mostly the change of band power over time; sensitive to movement |
| Ordinal networks, irreversibility | Follow the spectrum or sharp discharges |
| Path homology, resistance and neighbourhood complexes | Loops from pure noise or from single sources, or nothing found |
| Laplacian reference | Reduces spread between electrodes but weakens true coupling |
| Support vector machine on all loops | A second answer beside the verdict; its gain can also come from measuring the same thing more precisely |
| An ordinary measure of repeating discharges | The one tried did not follow discharges (0.02) but did follow real rhythm loops (0.88) |

**On hold, not rejected:** Mapper, map peaks and lag share.

## What the literature says
- No study of persistent homology on EEG after cardiac arrest or in postanoxic coma was found.
- Closest studies: Chang 2026 (33 patients with disorders of consciousness, loops in EEG; the loop result was found under anaesthesia, 10.1007/s11571-026-10567-4) and Carrasco-Gomez 2021 (594 patients after cardiac arrest: ordinary coupling measures added to other EEG measures, 10.1016/j.clinph.2021.02.011).
- Of the 19 topological EEG studies we read (there are more): loop counts or Betti curves in 8, total persistence in 7, entropy in 6, landscapes in 5, longest loop in 4.
- Only one study with results (Bhaduri 2026, a preprint on sleep and dream reports, arXiv 2612.11605) tested against both surrogates and rich ordinary measures. It found more loops than in surrogates, but no gain in prediction.
- Kustermann 2020 (98 patients after cardiac arrest): good outcome went with higher modularity and lower clustering. Both are therefore among the ordinary measures. Its good group seems to include CPC 3, so it is not the same as CPC 1-2 here.

- Blevins 2021 (10.1038/s42005-021-00725-x): noise in weak links has a structure of its own.
- Sizemore 2018 (10.1007/s10827-017-0672-6) uses death divided by birth for loops over the density of a brain network, as the coupling part does. Bobrowski and Skraba 2023 covers clouds of points only.
- Palva 2018 (10.1016/j.neuroimage.2018.02.032): measures that ignore zero lag still give false links near true ones. This is why one pair of sources can look like a loop.

Many papers were read through an automatic summary, so check exact numbers in the paper before quoting them.
