"""Stage 2: windows (with optional overlap), artifact flags, background class, end to end."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from eegtda.cohort import metadata
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.preprocessing.edf import EdfFile
from eegtda.preprocessing.harmonize import harmonize_patient
from eegtda.schemas import BACKGROUND_CLASSES, WINDOW_COLUMNS
from eegtda.windows import stage as stage2
from eegtda.windows.artifacts import detect_artifacts, drop_rates, high_frequency_ratio
from eegtda.windows.background import background_features, classify_background
from eegtda.windows.windowing import contiguous_runs, make_window_table, non_overlapping_subset

from .edf_writer import write_edf
from .test_stage1 import LABELS_OLD

FS = 128.0


def _cfg(cfg_pilot: Config, **decisions) -> Config:
    return dataclasses.replace(cfg_pilot, decisions=cfg_pilot.decisions.override(**decisions))


# ---- windows -----------------------------------------------------------------------------
def test_non_overlapping_windows(cfg_pilot):
    t = make_window_table(cfg_pilot, "R", int(100 * FS), FS, days_from_arrest=2, start_time_of_day_s=9 * 3600)
    assert len(t) == 3  # 100 s of 30 s windows: the 10 s tail is dropped
    assert t["start_s"].tolist() == [0.0, 30.0, 60.0] and t["stop_s"].tolist() == [30.0, 60.0, 90.0]
    assert not t["overlap_prev"].any()
    assert t["start_sample"].tolist() == [0, 3840, 7680]
    assert np.allclose(t["clock_hour"], [9.0, 9 + 30 / 3600, 9 + 60 / 3600])
    assert t["t_since_rosc_h"].isna().all() and t["clock_bin"].isna().all()


def test_overlapping_windows(cfg_pilot):
    c = _cfg(cfg_pilot, window_overlap=0.5)
    t = make_window_table(c, "R", int(100 * FS), FS)
    assert t["start_s"].tolist() == [0.0, 15.0, 30.0, 45.0, 60.0]  # last full window ends at 90 s
    assert t["overlap_prev"].tolist() == [False, True, True, True, True]
    assert t["clock_hour"].isna().all()  # no header time given
    t75 = make_window_table(_cfg(cfg_pilot, window_overlap=0.75), "R", int(100 * FS), FS)
    assert t75["start_s"].iloc[1] == 7.5 and len(t75) == 10  # starts 0 ... 67.5
    with pytest.raises(ValueError):
        make_window_table(_cfg(cfg_pilot, window_overlap=1.0), "R", 1000, FS)


def test_recording_shorter_than_a_window_has_none(cfg_pilot):
    assert len(make_window_table(cfg_pilot, "R", int(20 * FS), FS)) == 0


def _table(rec, idx, valid, start, stop):
    return pd.DataFrame({"recording_id": rec, "window_idx": idx, "is_valid": valid, "start_s": start, "stop_s": stop})


def test_contiguous_runs_respect_gaps_and_file_boundaries():
    t = _table(["A"] * 5 + ["B"] * 3, [0, 1, 2, 3, 4, 0, 1, 2],
               [True, True, False, True, True, True, True, True],
               [0, 30, 60, 90, 120, 0, 30, 60], [30, 60, 90, 120, 150, 30, 60, 90])  # fmt: skip
    runs = contiguous_runs(t)
    assert [r.tolist() for r in runs] == [[0, 1], [3, 4], [5, 6, 7]]  # A|B boundary and the gap both split


def test_non_overlapping_subset_with_overlap_and_invalid_windows():
    # 50 % overlap, windows 0..5 start every 15 s and last 30 s; window 2 is invalid
    t = _table(["A"] * 6, range(6), [True, True, False, True, True, True],
               [0, 15, 30, 45, 60, 75], [30, 45, 60, 75, 90, 105])  # fmt: skip
    keep = non_overlapping_subset(t)
    assert keep.tolist() == [True, False, False, True, False, True]
    sel = t[keep]
    assert (sel["start_s"].to_numpy()[1:] >= sel["stop_s"].to_numpy()[:-1]).all()  # share no samples
    assert non_overlapping_subset(t, valid_only=False).tolist() == [True, False, True, False, True, False]


# ---- artifacts ---------------------------------------------------------------------------
def _eeg(n=3840, seed=0, amp=15.0):
    return np.random.default_rng(seed).normal(0, amp, (19, n))


def test_clean_window_has_no_flags(cfg_pilot):
    x = _eeg()
    assert detect_artifacts(x, FS, cfg_pilot.windows.artifact) == []


def test_suppressed_eeg_is_not_a_flatline(cfg_pilot):
    # deeply suppressed background (std 0.8 uV in every channel) is data, not a dead amplifier
    assert detect_artifacts(_eeg(amp=0.8), FS, cfg_pilot.windows.artifact) == []


def test_each_artifact_flag(cfg_pilot):
    a = cfg_pilot.windows.artifact
    x = _eeg()
    x[3, :] = 0.3  # constant channel
    assert detect_artifacts(x, FS, a) == ["flatline"]
    assert detect_artifacts(_eeg(), FS, a, flat_fraction=0.05) == ["flatline"]  # native-rate QC
    x = _eeg()
    x[5, 100] = 900.0
    assert "extreme_amplitude" in detect_artifacts(x, FS, a)
    t = np.arange(3840) / FS
    emg = _eeg(amp=1.0) + 40 * np.sin(2 * np.pi * 38 * t) * np.random.default_rng(1).normal(1, 0.3, 3840)
    assert high_frequency_ratio(_eeg(), FS) < 0.5 < high_frequency_ratio(emg, FS)
    assert detect_artifacts(emg, FS, a) == ["high_frequency"]
    assert detect_artifacts(_eeg(), FS, a, mains_ratio=0.5) == ["line_noise"]
    assert detect_artifacts(_eeg(), FS, a, mains_ratio=float("nan")) == []


def test_drop_rates():
    tab = pd.DataFrame({"site": ["a", "a", "b", "b"], "artifact_flags": ["flatline;line_noise", "", "flatline", ""],
                        "is_valid": [False, True, False, True]})  # fmt: skip
    out = drop_rates(tab, ["site"]).set_index("site")
    assert out.loc["a", "frac_invalid"] == 0.5 and out.loc["a", "frac_line_noise"] == 0.5
    assert out.loc["b", "frac_line_noise"] == 0.0 and out.loc["b", "frac_flatline"] == 0.5
    assert drop_rates(tab, []).loc[0, "n_windows"] == 4


# ---- background --------------------------------------------------------------------------
def _burst_suppression(n=3840, burst_s=1.0, quiet_s=2.0, seed=0, quiet_amp=1.5, burst_amp=40.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, quiet_amp / 4, (19, n))
    t, on = 0, True
    while t < n:
        step = int((burst_s if on else quiet_s) * FS)
        if on:
            x[:, t : t + step] = rng.normal(0, burst_amp, (19, min(step, n - t)))
        t, on = t + step, not on
    return x


def test_background_classes(cfg_pilot):
    b = cfg_pilot.windows.background
    assert classify_background(_eeg(amp=15.0), FS, b) == "continuous"
    assert classify_background(_eeg(amp=0.8), FS, b) == "suppressed"
    bs = _burst_suppression(burst_s=1.0, quiet_s=2.5)  # about 70 % suppressed, many bursts
    f = background_features(bs, FS, b)
    assert f["background_class"] == "burst_suppression" and 0.5 < f["suppression_fraction"] < 0.9 and f["n_bursts"] >= 2
    disc = _burst_suppression(burst_s=4.0, quiet_s=1.0)  # about 20 % suppressed
    assert classify_background(disc, FS, b) == "discontinuous"
    assert all(classify_background(w, FS, b) in BACKGROUND_CLASSES for w in (bs, disc))


def test_suppression_needs_every_channel_quiet(cfg_pilot):
    x = _eeg(amp=0.8)
    x[7] = _eeg(amp=30.0, seed=2)[7]  # one active channel breaks suppression everywhere
    assert classify_background(x, FS, cfg_pilot.windows.background) == "continuous"


def test_rules_are_absolute_not_patient_relative(cfg_pilot):
    b = cfg_pilot.windows.background
    quiet = _eeg(amp=0.8)
    assert classify_background(quiet, FS, b) == classify_background(quiet * 1.0, FS, b) == "suppressed"
    assert classify_background(quiet * 40, FS, b) == "continuous"  # same shape, 40x louder: a different class


# ---- end to end --------------------------------------------------------------------------
def _dataset(tmp_path, cfg, sections):
    """One patient, one file, sections = [(seconds, amplitude_uV), ...] at 256 Hz, 19 channels + EKG."""
    root = tmp_path / "ds"
    root.mkdir()
    rng = np.random.default_rng(5)
    parts = [rng.normal(0, a, (19, int(256 * s))) for s, a in sections]
    x = np.concatenate(parts, axis=1)
    sig = [(lab, 256.0, x[i]) for i, lab in enumerate(LABELS_OLD)] + [("EKG", 256.0, rng.normal(size=x.shape[1]))]
    write_edf(root / "R0.edf", sig)
    ed = EdfFile(root / "R0.edf")
    (root / "R0.json").write_text(json.dumps({"channels": [
        {"label": s.label, "physical_dimension": "uV", "sample_count": ed.n_samples(s.label),
         "sampling_rate_hz": 256.0} for s in ed.signals]}))  # fmt: skip
    pd.DataFrame([{"edf_file": "R0.edf", "json_file": "R0.json", "recording_key": "R0", "patient_key": "P1",
                   "edf_sequence": 1, "sex": "male", "cpc_discharge": 2, "days_from_arrest": 3,
                   "recording_duration_seconds": 100}]).to_csv(root / "metadata.csv", index=False)  # fmt: skip
    dcfg = dataclasses.replace(cfg, dataset=dataclasses.replace(cfg.dataset, metadata_csv=str(root / "metadata.csv")))
    metadata.build_patient_tables(dcfg)
    harmonize_patient(dcfg, "P1")
    return dcfg


def test_stage2_end_to_end(cfg_pilot, tmp_path):
    # 150 s: 60 s normal, 30 s of near-silence (suppressed), 60 s normal
    c = _dataset(tmp_path, cfg_pilot, [(60, 15.0), (30, 0.8), (60, 15.0)])
    stage2.run(c, "P1")
    t = pd.read_parquet(Paths.from_config(c).windows("P1"))
    assert list(t.columns) == list(WINDOW_COLUMNS)
    assert len(t) == 5 and t["window_id"].tolist() == [0, 1, 2, 3, 4]
    assert t["start_s"].tolist() == [0, 30, 60, 90, 120] and (t["days_from_arrest"] == 3).all()
    assert t["background_class"].tolist() == ["continuous", "continuous", "suppressed", "continuous", "continuous"]
    assert t["is_valid"].all() and (t["artifact_flags"] == "").all()
    assert not t["overlap_prev"].any() and (t["sedation_status"] == "unknown").all()


def test_stage2_with_window_overlap(cfg_pilot, tmp_path):
    c = _dataset(tmp_path, _cfg(cfg_pilot, window_overlap=0.5), [(150, 15.0)])
    stage2.run(c, "P1")
    t = pd.read_parquet(Paths.from_config(c).windows("P1"))
    assert t["start_s"].tolist() == [0, 15, 30, 45, 60, 75, 90, 105, 120]
    assert t["overlap_prev"].tolist() == [False] + [True] * 8
    assert non_overlapping_subset(t).sum() == 5  # the same five windows as without overlap
    assert [len(r) for r in contiguous_runs(t)] == [9]


def test_stage2_flags_a_flat_channel(cfg_pilot, tmp_path):
    # a disconnected electrode for the middle 60 s: every window touching it is flagged
    rng = np.random.default_rng(5)
    c = _dataset(tmp_path, cfg_pilot, [(150, 15.0)])
    # rewrite the EDF with channel 3 held constant between 45 s and 105 s
    x = rng.normal(0, 15.0, (19, 256 * 150))
    x[3, 256 * 45 : 256 * 105] = 7.0
    sig = [(lab, 256.0, x[i]) for i, lab in enumerate(LABELS_OLD)] + [("EKG", 256.0, rng.normal(size=x.shape[1]))]
    write_edf(tmp_path / "ds" / "R0.edf", sig)
    harmonize_patient(c, "P1")
    stage2.run(c, "P1")
    t = pd.read_parquet(Paths.from_config(c).windows("P1"))
    # the electrode is dead from 45 s to 105 s: windows 30-60, 60-90 and 90-120 touch it
    assert t["artifact_flags"].tolist() == ["", "flatline", "flatline", "flatline", ""]
    assert t["is_valid"].tolist() == [True, False, False, False, True]
