# 3. Why it is built this way

**About the evidence:** the numbers come from own simulations with made-up patients, or from the literature where stated. No simulation looks like real coma EEG. They can show that a method fails or that one choice is better than another in that situation. They cannot show what to expect in patients.

## Overall design

| Choice | Reason |
|---|---|
| The question is about added information, not prediction | Topological measures often follow ordinary ones, such as how slow the EEG is. A difference between CPC groups alone would not show that topology adds anything |
| Only "added value" has a p-value | It is the study question. The trend is shown with intervals only |
| Measures are selected without CPC | The CPC test then stays valid, and all patients can be used at once |
| Two parts with separate verdicts | They look at different things. One must not rescue the other |
| Every measure is reported, four are judged | Nothing is hidden, but each extra judged measure makes the correction stricter |
| "Unique" is reported but is no requirement | Its value depends on the list, falls with better ordinary measures and is unreliable with few patients. The CPC test already asks the same question directly |
| The same minutes and the same number of pieces for every patient | Estimation noise pulls the measures towards zero, so unequal amounts of data would look like differences between patients |
| Minutes close together in one recording | Pooling assumes a stable direction of the lag. Spread-out minutes would also make the time span depend on recording length, which may depend on outcome |
| Days 1-2 | Only whole days since the arrest are known. Days 1-2 always contain the 24-48 hour period |
| Only recordings with all 19 electrodes | No guessing of missing electrodes, and the same network for everyone |
| Patients suppressed half of the time or more are not judged | Suppression is a real finding, but in mostly suppressed EEG the coupling is mainly noise. The result with them included is shown beside the main one |

## Coupling part

| Choice | Reason |
|---|---|
| dwPLI² | Ignores zero-lag coupling, which one source seen by several electrodes creates. Debiased, so it does not grow with little data |
| 4-13 Hz | More independent samples per minute than slower bands, so less noise. Delta, theta and alpha are reported separately |
| 2-second pieces, 50 % overlap | Overlap reduces the noise. The bias it adds is small for ordinary EEG |
| One network from all minutes | One minute is too noisy, and a stable ring can hide in the surrogates of a single minute |
| Surrogates flip the sign of whole blocks, the same for all pairs, exactly half of them | Removes a consistent lag but keeps the noise pattern between pairs. Separate signs per pair gave wrong results when one source reaches many electrodes |
| Electrode strength removed before ranking | One strong electrode otherwise decides the order, and such networks have almost no loops |
| Distance **not** removed for the judged measures | Removing it also removes rings of neighbouring electrodes: in simulations a ring around the rim was found in 5 % of the runs with the correction and in 45 % without. The price is that coupling that only falls with distance can give some loops. Mean coupling at four distances is therefore on the ordinary list, and the corrected version is reported |
| Every edge rank, no threshold | Results at one density depend on the density chosen |
| 20 shaken copies | One chance connection can fill a loop; averaging makes the measures more repeatable |
| Longest and total are judged, entropy is not | In made-up networks entropy put the patients in nearly the same order as total (rank correlation 0.90); longest did not (0.51) |

## Signal part

| Choice | Reason |
|---|---|
| One electrode at a time | The peer-reviewed EEG studies found that use delays and several electrodes do this. It was **not** shown to find more than other designs |
| 7 delays, first zero of the autocorrelation | Common practice. 5 or 9 delays gave nearly the same order of patients for total and entropy |
| Minus linear surrogates | Without subtraction the measures mostly follow the share of slow activity |
| Ends of the segment matched, one surrogate per electrode | Otherwise a jump at the seam looks like fast activity |
| Total and entropy are judged, number is not | Number and entropy were almost the same measure (r = 0.95) |
| Longest loop only reported | It depends on segment length and settings |
| Betti-2 not calculated | Much slower, with no sign that it shows more than Betti-1 here |
| Not called an "attractor" | Takens' theorem needs a long, noise-free, deterministic signal. EEG segments are not that |

## Ordinary measures and the test

| Choice | Reason |
|---|---|
| A long list (32 / 52), each with a reason | If an ordinary measure is missing, topology can look new when it is not. In made-up data a list of about 12 gave about twice as many false findings. See document 6 |
| Reduced to components holding 90 % of the variance | Many measures overlap; this uses fewer numbers per patient without choosing by outcome |
| Ranks instead of raw values | One extreme patient cannot decide the result |
| A curved prediction of the measure is added to the ordinary model | Otherwise a curved relation with an ordinary measure looks like new information |
| Triangles, 4-cliques and Betti-0 kept apart | They are what the loops are made of, not ordinary EEG measures. Whether loops add to them is shown separately |
| Noise-corrected version beside the main result | Two noisy measures of the same thing can both seem to add. It is no requirement, because it has less power and rests on more assumptions |
| Reliable at least 0.5 | Half or more of the difference between patients must repeat within the same recording |
| Check of the whole test (made-up cohorts of 350 patients) | With loops that hold nothing new about CPC, "adds" was shown in 3-5 % of 100 cohorts, as it should be. With clear own information (half of the measure, strongly related to CPC) it was found in 28 and 29 of 30. Real effects may be much weaker |
| The support vector machine decides nothing | Its gain can also come from measuring the same thing more precisely |

## How to read the results

- **A coupling loop is not a brain circuit.** One pair of lagged sources can make a 4-electrode loop on the scalp. The measures describe how coupling is arranged between electrodes.
- **The coupling measures are not evidence of nonlinear dynamics.** They are calculated from linear coupling.
- **A signal measure that differs from its surrogates** means "not a steady linear signal". Bursts, discharges and artifacts count too.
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

**On hold, not rejected:** Mapper, map peaks and lag share.

## What the literature says
- No study of persistent homology on EEG after cardiac arrest or in postanoxic coma was found.
- Of 19 topological EEG studies: loop counts or Betti curves in 8, total persistence in 7, entropy in 6, landscapes in 5, longest loop in 4.
- Only one study with results (Bhaduri 2026, a preprint) tested against both surrogates and rich ordinary measures. It found more loops than in surrogates, but no gain in prediction.
- Kustermann 2020 (98 patients after cardiac arrest): good outcome went with higher modularity and lower clustering. Both are therefore among the ordinary measures.

Many papers were read through an automatic summary, so check exact numbers in the paper before quoting them.
