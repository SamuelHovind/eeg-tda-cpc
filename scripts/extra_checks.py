"""Extra checks of a finished part 1 of eeg-tda-cpc 1.1.4. Never reads CPC, never writes a file, changes nothing in the study.

  python extra_checks.py --config configs/viking.yaml      from the program folder, after part 1 is finished

It may lie in scripts/ or anywhere else, but NOT in src/: a changed file there makes the program refuse the CPC test.
It reads what Stage 3 saved and prints counts of patients (1-4 as "<5"). Check the text before it leaves the secure side.

1  weak EEG counted as suppressed   patients left out at 50 % who would stay if EEG had to be flat for 1 second
2  flat EEG hidden by fast noise     patients kept who would be 50 % suppressed after a 35 Hz filter
3  little suppression                how many patients the signal line "suppressed under 5 %" rests on
4  steady lag                        whether the coupling keeps its direction over the minutes, which pooling assumes
"""

import argparse

import numpy as np
from scipy.ndimage import binary_dilation, maximum_filter1d, minimum_filter1d
from scipy.signal import butter, sosfiltfilt

FS = 128


def flat_share(b, longer_s):
    """b (18, T) microvolts. Share that is flat for 0.5 s + longer_s in 75 % of the channels; 0 = the rule of 1.1.4."""
    n = FS // 2
    ptp = maximum_filter1d(b, n, axis=1, mode="nearest") - minimum_filter1d(b, n, axis=1, mode="nearest")
    low = np.percentile(ptp, 75, axis=0) < 10
    d = np.flatnonzero(np.diff(np.r_[0, low.astype(int), 0]))
    keep = np.zeros(low.size, bool)
    for a, e in zip(d[::2], d[1::2]):
        if e - a >= max(1, int(longer_s * FS)):
            keep[a:e] = True
    return float(binary_dilation(keep, np.ones(n, bool)).mean())


def suppression(x, longer_s, low_pass=False):
    """Mean over the clean 5 s pieces x (S, 19, T)."""
    from eegtda.preprocessing.harmonize import bipolar

    out = []
    for s in x:
        b = bipolar(s.astype(float))
        if low_pass:
            b = sosfiltfilt(butter(4, 35, fs=FS, output="sos"), b, axis=1)
        out.append(flat_share(b, longer_s))
    return float(np.mean(out))


def lag(p):
    """(pooled / mean of single minutes, share of clear links with the same direction in both halves), or None
    when the patient has too little coupling to say anything."""
    clear = np.ones(p["pn_ta_z"].size, bool)
    for z, s in zip(p["pn_ta_halves"], p["pn_ta_half_surrogates"]):
        clear &= z > np.sort(s, axis=0)[-max(1, int(0.05 * (len(s) + 1)))]
    one = p["pn_ta_windows"].mean(axis=0)
    if clear.sum() < 5:
        clear = None
    minute = float(one.mean())
    ratio = float(p["pn_ta_z"].mean() / minute) if minute > 0.01 else None
    a, b = p["pn_ta_signed_halves"]
    return ratio, None if clear is None else float(np.mean(np.sign(a[clear]) == np.sign(b[clear])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/viking.yaml")
    a = ap.parse_args()
    from eegtda.cohort.metadata import eligible_ids
    from eegtda.paths import Paths
    from eegtda.study import _load
    from eegtda.utils.outcome_guard import outcome_blind

    cfg = _load(a.config)
    paths = Paths.from_config(cfg)
    if not (paths.results / "study" / "milestone1.json").exists():
        print("STOP: part 1 is not finished.")
        return 1
    show = lambda n: "<5" if 0 < n < 5 else str(int(n))  # noqa: E731
    out = {k: 0 for k in ("left", "left_few", "weak", "kept", "hidden", "calm", "no_couple")}
    ratio, same = [], []
    with outcome_blind():
        for i in eligible_ids(cfg):
            f = paths.connectivity(i)
            if not f.exists():
                continue
            with np.load(f) as z:
                if "pn_suppression" not in z.files:
                    continue
                p = {k: z[k] for k in ("pn_suppression", "dl_x", "pn_ta_z", "pn_ta_halves", "pn_ta_half_surrogates",
                                       "pn_ta_windows", "pn_ta_signed_halves")}
            s, x = float(p["pn_suppression"]), p["dl_x"]
            if s >= 0.5:
                out["left"] += 1
                if len(x) < 12:
                    out["left_few"] += 1
                else:
                    out["weak"] += suppression(x, 0.5) < 0.5
                continue
            out["kept"] += 1
            out["calm"] += s < 0.05
            if len(x) >= 12:
                out["hidden"] += suppression(x, 0.5, low_pass=True) >= 0.5
            r, d = lag(p)
            if r is None:
                out["no_couple"] += 1
            else:
                ratio.append(r)
            if d is not None:
                same.append(d)
    k = out["kept"]
    print("EXTRA CHECKS (no CPC used)")
    print(f"  patients kept {show(k)}, left out as suppressed half of the time or more {show(out['left'])}")
    print(f"1 of those left out, not suppressed half of the time if EEG must be flat for 1 second: {show(out['weak'])}"
          f" (too few clean pieces to say: {show(out['left_few'])})")
    print(f"2 of those kept, suppressed half of the time once activity above 35 Hz is removed: {show(out['hidden'])}")
    print(f"3 of those kept, suppressed under 5 % of the time: {show(out['calm'])}")
    print("    under 250: do not interpret the signal line `only patients suppressed under 5 %`")
    for name, v, low, what in (("pooled coupling / mean of single minutes", ratio, 0.5, "under 0.5"),
                               ("clear links with the same direction in both halves", same, 0.8, "under 80 %")):
        if len(v) < 20:
            print(f"4 {name}: too few patients with coupling")
            continue
        q = np.percentile(v, [25, 50, 75])
        print(f"4 {name}: median {q[1]:.2f} (middle half {q[0]:.2f} to {q[2]:.2f}); {what} in {show(np.sum(np.array(v) < low))} of {show(len(v))}")
    print("    a steady lag gives about 1 on both; if many patients are low, `not shown` in the coupling part says little")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
