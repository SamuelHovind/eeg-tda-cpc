# Simulations

Toy simulations that informed design decisions. They are not the data: they show which design
choices matter and in which direction, not effect sizes. Scripts live in `scripts/`.

## Short recordings: window length, window overlap, sub-epoch overlap (`scripts/sim_short_recording.py`)

Why: the real data are mostly one ~15-20 min recording per patient (median 20 min on days 1-2;
coverage counts, 2026-11-24), so a patient cloud holds about 40 points (30 s windows) instead of
the 300 assumed earlier.

Model (all assumptions):
- 171-d connectivity state = A u(t) + estimator noise, u(t) in R^2.
- "Ring" patient: u moves around the unit circle (one revolution per T_rev min, with phase diffusion).
  "Blob" patient: 2-d Ornstein-Uhlenbeck process with the same covariance and a matched correlation time.
- Estimator noise is independent per sub-epoch and edge; a window averages its K sub-epochs, so the
  noise variance falls as 1/K and overlapping windows share noise. Calibrated to the measured null SD
  in `docs/dwpli_subepochs.md`: 0.045 at K=15 (30 s window, 2 s sub-epochs, no overlap). The toy then gives
  0.032 at K=29 (measured 0.027), 0.078 at K=5, 0.058 at K=9 and 0.023 at K=59 (not measured). 2 s sub-epochs
  with 50% overlap give K=29 in a 30 s window, K=59 in 60 s and K=9 in 10 s.
- Signal strength = per-edge RMS of the ring: 0.015, 0.025 or 0.04 (noise SD 0.045 at K=15).
- Readout: longest H1 bar after dividing distances by their median. 60 patients per group; the AUC
  standard error is about 0.04. The second number is a noise-level confound check (two blob groups
  differing only in noise SD x1.5; |2 AUC - 1|, 0 = readout unaffected; its standard error is about 0.09, so
  only large values mean anything).

Every design uses the same 20 min = 1200 s of data. Points: 30 s -> 40, 10 s -> 120, 60 s -> 20,
30 s with 50% window overlap -> 79, 60 s with 50% overlap -> 39, 60 s with a 10 s hop -> 115.

Ring-vs-blob AUC at the lowest signal (per-edge RMS 0.015), T_rev = 5 / 20 / 60 min:

| Design | 5 min | 20 min | 60 min |
|---|---|---|---|
| 30 s, K=15 | 0.63 | 0.56 | 0.55 |
| 30 s, K=29 | 0.83 | 0.85 | 0.51 |
| 10 s, K=5 | 0.52 | 0.62 | 0.52 |
| 10 s, K=9 | 0.61 | 0.56 | 0.51 |
| 60 s, K=59 | 0.98 | 0.94 | 0.42 |
| 30 s, K=29, 50% window overlap | 0.69 | 0.33 | 0.42 |
| 60 s, K=59, 50% window overlap | 0.98 | 0.77 | 0.40 |
| 60 s, K=59, hop 10 s | 0.99 | 0.80 | 0.34 |

At signal 0.025: 30 s and 60 s windows without overlap separate the groups (0.96-1.00 for T_rev <= 20 min), 10 s
windows with K=5 or 9 stay poor (0.59-0.80), and overlapping windows are 0.84-0.90 at 20 min. At signal 0.04
everything with K >= 29 is 0.91-1.00. Full output: run the script.

Reading:
1. **Shorter windows do not help.** Three times the points, each noisier, never beat 30 s windows and were
   clearly worse at low and moderate signal (0.59-0.80 at signal 0.025 where 30 s windows give 0.97-1.00).
   More noisy points do not average out in a persistence readout.
2. **Sub-epoch overlap helps** (K 15 -> 29: 0.63 -> 0.83 and 0.56 -> 0.85 at the lowest signal). This is the effect
   the earlier noise simulation found. Proposed default is now 2 s with 50% overlap.
3. **Longer windows, fewer points, did best** at low signal (60 s: 20 points, AUC 0.98 / 0.94). The earlier
   "block mean" result is the same effect. The cost is blurring of states shorter than about a minute,
   which this toy does not contain.
4. **Overlap between windows gives no gain** and is usually worse than the same windows without overlap
   (e.g. 0.33 vs 0.85 for 30 s windows at the lowest signal): neighbouring points are near-duplicates with
   correlated noise. The 60 s sliding design with a 10 s hop also had the largest noise-level confound in two of
   three signal levels at 20 min (0.24, 0.51), suggestive only. Clouds therefore draw from the non-overlapping
   subset; window overlap stays an option mainly for the temporal endpoint.
5. **Slow states cannot be seen by any design.** With one revolution per 60 min, a 20 min recording samples an
   arc, and the readout reverses (AUC below 0.5). Whether real states move fast enough for a 20 min
   recording to sample the repertoire is exactly what the split-half pilot must show.

Calibration note: a first version of this toy assumed an SD of 0.027 at K=15; the measured value is 0.045 (0.027
is the K=29 value). It was recalibrated before these numbers were recorded.
