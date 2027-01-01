"""Counts for reading the results, made at the end of part 1 without CPC. In version 1.1.4 these were separate scripts.

`before_the_test`: four checks of the analysed patients
  weak EEG       left out at 50 % suppression, but not if EEG had to be flat for 1 second
  hidden         kept, but 50 % suppressed once activity above 35 Hz is removed: fast noise hides flat EEG
  little         how many patients the signal line "suppressed under 5 %" rests on
  steady lag     whether the coupling keeps its direction over the minutes, which pooling assumes
`minutes_and_days`: how many patients another recording length or other days would give. Rounded to 5, because these
counts are parts of each other and of the numbers in data_use.txt.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, maximum_filter1d, minimum_filter1d
from scipy.signal import butter, sosfiltfilt

from eegtda.cohort.metadata import eligible_ids, index_recordings
from eegtda.config import Config
from eegtda.connectivity.pooled import choose_windows
from eegtda.milestone1 import LITTLE_SUPPRESSION, near
from eegtda.paths import Paths
from eegtda.preprocessing.harmonize import bipolar

LENGTHS = (8, 10, 12, 15, 20)  # minutes
MOST = 3  # stretches counted per recording
DAYS = (("day 0", 0, 0), ("day 1", 1, 1), ("day 2", 2, 2), ("day 3", 3, 3), ("days 4-5", 4, 5), ("days 6-7", 6, 7), ("day 8 or later", 8, 10**9))


# ---- before the test ----------------------------------------------------------------------------------
def flat_share(b: np.ndarray, fs: int, longer_s: float, cfg: Config) -> float:
    """b (18, T) microvolts. Share of the time that is flat for the usual window + longer_s; 0 = the rule of the study."""
    g = cfg.windows.background
    n = int(round(g.local_window_s * fs))
    ptp = maximum_filter1d(b, n, axis=1, mode="nearest") - minimum_filter1d(b, n, axis=1, mode="nearest")
    low = np.percentile(ptp, g.channel_percentile, axis=0) < g.suppression_threshold_uv
    d = np.flatnonzero(np.diff(np.r_[0, low.astype(int), 0]))
    keep = np.zeros(low.size, bool)
    for a, e in zip(d[::2], d[1::2]):
        if e - a >= max(1, int(longer_s * fs)):
            keep[a:e] = True
    return float(binary_dilation(keep, np.ones(n, bool)).mean())


def suppression(x: np.ndarray, cfg: Config, low_pass: bool = False) -> float:
    """Mean over the clean 5 s pieces x (S, 19, T), when EEG has to be flat for 1 second."""
    fs, out = int(cfg.preprocessing.target_sfreq_hz), []
    sos = butter(4, 35, fs=fs, output="sos")
    for s in x:
        b = bipolar(s.astype(float))
        out.append(flat_share(sosfiltfilt(sos, b, axis=1) if low_pass else b, fs, 0.5, cfg))
    return float(np.mean(out))


def steady(p: dict[str, np.ndarray]) -> tuple[float | None, float | None]:
    """(pooled coupling / mean of the single minutes, share of clear links with the same direction in both halves); None when
    the patient has too little coupling to say anything."""
    clear = np.ones(p["pn_ta_z"].size, bool)
    for z, s in zip(p["pn_ta_halves"], p["pn_ta_half_surrogates"]):
        clear &= z > np.sort(s, axis=0)[-max(1, int(0.05 * (len(s) + 1)))]
    minute = float(p["pn_ta_windows"].mean())
    a, b = p["pn_ta_signed_halves"]
    return (float(p["pn_ta_z"].mean() / minute) if minute > 0.01 else None,
            float(np.mean(np.sign(a[clear]) == np.sign(b[clear]))) if clear.sum() >= 5 else None)  # fmt: skip


def before_the_test(cfg: Config, suppression_max: float) -> dict[str, Any]:
    paths, few = Paths.from_config(cfg), cfg.delay.min_segments
    keys = ("pn_suppression", "dl_x", "pn_ta_z", "pn_ta_halves", "pn_ta_half_surrogates", "pn_ta_windows", "pn_ta_signed_halves")
    kept = left = weak = hidden = calm = 0
    ratio, same = [], []
    for i in eligible_ids(cfg):
        if not paths.connectivity(i).exists():
            continue
        with np.load(paths.connectivity(i)) as z:
            if "pn_suppression" not in z.files:
                continue
            p = {k: z[k] for k in keys}
        s, enough = float(p["pn_suppression"]), len(p["dl_x"]) >= few
        if s >= suppression_max:
            left += 1
            weak += enough and suppression(p["dl_x"], cfg) < suppression_max
            continue
        kept += 1
        calm += s < LITTLE_SUPPRESSION
        hidden += enough and suppression(p["dl_x"], cfg, low_pass=True) >= suppression_max
        r, d = steady(p)
        ratio += [] if r is None else [r]
        same += [] if d is None else [d]
    n = lambda v: "<5" if 0 < v < 5 else str(near(int(v), kept))  # noqa: E731
    out = {f"left out as suppressed, but not if EEG had to be flat for 1 second (over {round(0.05 * kept)}: report it)": n(weak),
           f"analysed, but mostly suppressed once activity above 35 Hz is removed (over {round(0.05 * kept)}: report it)": n(hidden),
           f"analysed and suppressed under {LITTLE_SUPPRESSION:.0%} of the time (under 250: do not read that signal line)": n(calm)}  # fmt: skip
    for name, v, low, what in (("steady lag: pooled coupling / mean of single minutes", ratio, 0.5, "under 0.5"),
                               ("steady lag: clear links with the same direction in both halves", same, 0.8, "under 80 %")):  # fmt: skip
        if len(v) < 20:
            out[name] = "too few patients with coupling"
            continue
        q = np.percentile(v, [25, 50, 75])
        out[name] = f"median {q[1]:.2f} (middle half {q[0]:.2f} to {q[2]:.2f}); {what} in {n(np.sum(np.array(v) < low))} patients"
    return out


# ---- minutes and days -----------------------------------------------------------------------------------
def rounded(n: int) -> str:
    return "0" if n == 0 else "<5" if n < 5 else str(5 * int(n / 5 + 0.5))


def stretches(table: pd.DataFrame, n: int, most: int = MOST) -> int:
    """How many stretches of n usable minutes follow each other in the recording that the study would choose."""
    t = table.reset_index(drop=True)
    pos, info = choose_windows(t, n)
    if not pos.size or info["n_recordings"] != 1:
        return int(pos.size > 0)
    here = t["recording_id"].astype(str) == str(t["recording_id"].iloc[pos[0]])
    return min(most, int((here & t["usable"].astype(bool)).sum()) // n)


def minutes_and_days(cfg: Config, suppression_max: float) -> dict[str, Any]:
    paths, ids, rec = Paths.from_config(cfg), eligible_ids(cfg), index_recordings(cfg)
    r = rec[rec["eeg_complete"].astype(bool)]
    d, other = np.floor(r["days_from_arrest"].astype(float)), ~r["patient_id"].isin(ids)
    out: dict[str, Any] = {"patients with a 19-electrode recording, per day (of these without one on the days of the study)": {
        name: f"{rounded(r.loc[(d >= lo) & (d <= hi), 'patient_id'].nunique())} ({rounded(r.loc[(d >= lo) & (d <= hi) & other, 'patient_id'].nunique())})"
        for name, lo, hi in DAYS}}  # fmt: skip
    count = {k: [0] * MOST for k in LENGTHS}
    for i in ids:
        t = pd.read_parquet(paths.windows(i)) if paths.windows(i).exists() else pd.DataFrame()
        for k in LENGTHS if len(t) else ():
            n = int(round(k * 60 / cfg.windows.length_s))
            pos, _ = choose_windows(t, n)
            if pos.size and t["suppression_fraction"].astype(float).to_numpy()[pos].mean() < suppression_max:
                for j in range(stretches(t, n)):
                    count[k][j] += 1
    out["patients who could be analysed with another recording length (with 2 stretches in one recording; with 3)"] = {
        f"{k} minutes": f"{rounded(a)} ({rounded(b)}; {rounded(c)})" for k, (a, b, c) in count.items()}  # fmt: skip
    return out
