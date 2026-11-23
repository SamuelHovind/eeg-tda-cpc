# dwPLI sub-epoch design (decision `sub_epoch_design`)

Each window of W seconds (30 or 60) is cut into K sub-epochs of L seconds with a Hann taper; the
debiased wPLI^2 is computed per frequency bin across the K sub-epochs and averaged over the band.
The pilot (Stage 4) may compare designs; the proposal is the plain non-overlapping design.

| Design (W = 30 s unless stated) | K | Band-average SD (null) | Plain wPLI^2 (null) |
|---|--:|--:|--:|
| L 2 s, 0 % overlap | 15 | 0.045 | 0.123 |
| L 2 s, 50 % overlap | 29 | 0.027 | 0.069 |
| L 2 s, 0 %, W = 60 s | 30 | 0.027 | 0.066 |
| L 1 s, 0 % | 30 | 0.031 | 0.065 |
| L 4 s, 0 % | 7 | 0.066 | 0.248 |

Simulation: two independent pink-noise channels, 200 Hz, 4-13 Hz, Hann taper, 400 repetitions per
design (user's run; reproduced independently). The debiased mean was 0.000 +/- 0.003 in every design.
So 50 % overlap with a Hann taper gives about the noise of a 60 s window while keeping 30 s time
resolution. Neighbouring Hann segments are close to independent because the taper down-weights the
shared edges.

## What was checked beyond the null case

1. **True coupling (reference 300 s, K = 150, wPLI^2 ~ 0.55).** The debiased estimator is
   unbiased only under the null. With coupling it has a finite-K ratio bias of about -0.8/K
   (K = 15: 0.491, 29 with overlap: 0.519, 30 without: 0.522, 60 s: 0.522, K = 7: 0.423).
   Overlap behaves like its nominal K: it neither adds nor removes this bias.
   Weak coupling: the difference between overlap and no overlap was 0.000 (K = 15: -0.007).
2. **Split-half reliability.** Odd/even halves of overlapping sub-epochs share data. Simulated
   split-half correlations stayed within -0.035 .. +0.040 (SE 0.03-0.04, 600-1000 reps), null and
   coupled, so contamination from overlap is not detectable at that precision. The pilot still uses
   contiguous first/second blocks (`half="first"/"second"`) because they share no samples and are
   free insurance.

## Rules the code follows

* **Fix K.** The coupled bias depends on K, so K must be the same for every window and patient.
  Drop whole windows that cannot supply it; never drop single sub-epochs from a window.
* Compare designs only within a design. Levels differ between designs (overlap and window length
  change both noise and the small coupled bias), so do not pool clouds built under different designs.
* Report values as the debiased wPLI^2 estimate; it can be slightly negative (not clipped).
* The design is a locked decision: pilot -> `eegtda decisions lock sub_epoch_design '{sub_epoch_s: 2.0, overlap: 0.5}' --rationale ...`.

## Open

* The pilot should compare designs by the pre-registered split-half ratio, not by null noise alone.
* Mains and low-frequency content: for 4-13 Hz with L = 2 s the frequency resolution is 0.5 Hz
  (19 bins); the delta band (1-4 Hz) has only ~7 bins at L = 2 s, so the secondary band may need a
  longer L. This is not yet tested; the simulation only covers 4-13 Hz.
