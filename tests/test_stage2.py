"""Stage 2 (pipeline v2): windows at two scales, sub-epoch QC, background class, end to end."""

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
from eegtda.schemas import BACKGROUND_CLASSES, window_columns
from eegtda.windows import stage as stage2
from eegtda.windows.artifacts import detect_artifacts, drop_rates, high_frequency_ratio
from eegtda.windows.background import (
    background_features,
    classify_background,
    median_channel_rms_uv,
)
from eegtda.windows.subepochs import (
    clean_subepochs,
    mask_to_str,
    required_clean,
    str_to_mask,
    subepoch_plan,
)
from eegtda.windows.windowing import make_window_table, window_lengths

from .edf_writer import write_edf
from .test_stage1 import LABELS_OLD

FS = 128.0


def _cfg(cfg_pilot: Config, **decisions) -> Config:
    return dataclasses.replace(cfg_pilot, decisions=cfg_pilot.decisions.override(**decisions))


# ---- windows ----------------------------------------------------------------------------
def test_non_overlapping_windows_at_two_scales(cfg_pilot):
    assert window_lengths(cfg_pilot) == {"primary": 60.0, "variability": 30.0}
    t = make_window_table(
        "R", int(150 * FS), FS, 60.0, "primary", days_from_arrest=2, start_time_of_day_s=9 * 3600
    )
    assert t["start_s"].tolist() == [0.0, 60.0] and t["stop_s"].tolist() == [
        60.0,
        120.0,
    ]  # 30 s tail dropped
    assert t["start_sample"].tolist() == [0, 7680] and (t["n_samples"] == 7680).all()
    assert np.allclose(t["clock_hour"], [9.0, 9 + 60 / 3600]) and (t["scale"] == "primary").all()
    assert t["t_since_rosc_h"].isna().all() and t["clock_bin"].isna().all()
    v = make_window_table("R", int(150 * FS), FS, 30.0, "variability")
    assert v["start_s"].tolist() == [0.0, 30.0, 60.0, 90.0, 120.0] and v["clock_hour"].isna().all()
    assert len(make_window_table("R", int(50 * FS), FS, 60.0)) == 0
    with pytest.raises(ValueError):
        make_window_table("R", 1000, FS, 30.0, "other")


# ---- sub-epochs --------------------------------------------------------------------------
def test_subepoch_plans_and_k(cfg_pilot):
    p = subepoch_plan(cfg_pilot, "theta_alpha", int(60 * FS), FS)
    assert (p.n_seg, p.n_max, p.k) == (256, 59, 50) and p.starts[1] == 128
    d = subepoch_plan(cfg_pilot, "delta", int(60 * FS), FS)
    assert (d.n_seg, d.n_max, d.k) == (512, 29, 24)
    assert (
        subepoch_plan(cfg_pilot, "theta_alpha", int(30 * FS), FS).k == 24
    )  # 29 sub-epochs in 30 s
    assert subepoch_plan(cfg_pilot, "delta", int(30 * FS), FS).k == 11  # 14 sub-epochs in 30 s
    assert required_clean(10, 0.85) == 8 and required_clean(20, 1.0) == 20
    with pytest.raises(ValueError):
        required_clean(2, 0.85)
    with pytest.raises(ValueError):
        required_clean(10, 0.0)
    with pytest.raises(ValueError):
        subepoch_plan(cfg_pilot, "delta", int(3 * FS), FS)


def test_spike_flags_only_the_subepochs_that_contain_it(cfg_pilot):
    plan = subepoch_plan(cfg_pilot, "theta_alpha", int(60 * FS), FS)
    x = _eeg(n=int(60 * FS))
    x[4, int(10.5 * FS)] = 900.0
    mask, flags = clean_subepochs(x, FS, plan, cfg_pilot.windows.artifact)
    assert np.flatnonzero(~mask).tolist() == [9, 10]  # 2 s sub-epochs starting at 9 s and 10 s
    assert flags == {"extreme_amplitude": 2}


def test_stage1_qc_bins_flag_the_subepochs_they_touch(cfg_pilot):
    plan = subepoch_plan(cfg_pilot, "delta", int(60 * FS), FS)  # 4 s sub-epochs every 2 s
    qc = {"bin_s": np.array(5.0), "flat_fraction": np.zeros(24), "mains_ratio": np.full(24, np.nan)}
    qc["flat_fraction"][2] = 0.1  # 10-15 s: a channel was flat in the native signal
    mask, flags = clean_subepochs(_eeg(n=int(60 * FS)), FS, plan, cfg_pilot.windows.artifact, qc)
    # sub-epochs [s, s+4) with s = 0, 2, ...: those overlapping [10, 15) start at 8, 10, 12, 14
    assert (plan.starts[~mask] / FS).tolist() == [8.0, 10.0, 12.0, 14.0] and flags == {
        "flatline": 4
    }
    qc["mains_ratio"][:] = 0.5
    mask, flags = clean_subepochs(
        _eeg(n=int(60 * FS)), FS, plan, cfg_pilot.windows.artifact, qc, 60.0
    )
    assert not mask.any() and flags["line_noise"] == plan.n_max


def test_mask_strings():
    m = np.array([True, False, True, True])
    assert mask_to_str(m) == "1011" and str_to_mask("1011").tolist() == m.tolist()
    with pytest.raises(ValueError):
        str_to_mask("10x1")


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
    emg = _eeg(amp=1.0) + 40 * np.sin(2 * np.pi * 38 * t) * np.random.default_rng(1).normal(
        1, 0.3, 3840
    )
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
    assert (
        f["background_class"] == "burst_suppression"
        and 0.5 < f["suppression_fraction"] < 0.9
        and f["n_bursts"] >= 2
    )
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
    assert (
        classify_background(quiet, FS, b) == classify_background(quiet * 1.0, FS, b) == "suppressed"
    )
    assert (
        classify_background(quiet * 40, FS, b) == "continuous"
    )  # same shape, 40x louder: a different class


# ---- end to end --------------------------------------------------------------------------
def _dataset(tmp_path, cfg, sections):
    """One patient, one file, sections = [(seconds, amplitude_uV), ...] at 256 Hz, 19 channels + EKG."""
    root = tmp_path / "ds"
    root.mkdir()
    rng = np.random.default_rng(5)
    parts = [rng.normal(0, a, (19, int(256 * s))) for s, a in sections]
    x = np.concatenate(parts, axis=1)
    sig = [(lab, 256.0, x[i]) for i, lab in enumerate(LABELS_OLD)] + [
        ("EKG", 256.0, rng.normal(size=x.shape[1]))
    ]
    write_edf(root / "R0.edf", sig)
    ed = EdfFile(root / "R0.edf")
    (root / "R0.json").write_text(json.dumps({"channels": [
        {"label": s.label, "physical_dimension": "uV", "sample_count": ed.n_samples(s.label),
         "sampling_rate_hz": 256.0} for s in ed.signals]}))  # fmt: skip
    pd.DataFrame([{"edf_file": "R0.edf", "json_file": "R0.json", "recording_key": "R0", "patient_key": "P1",
                   "edf_sequence": 1, "sex": "male", "cpc_discharge": 2, "days_from_arrest": 2,
                   "recording_duration_seconds": 100}]).to_csv(root / "metadata.csv", index=False)  # fmt: skip
    dcfg = dataclasses.replace(
        cfg, dataset=dataclasses.replace(cfg.dataset, metadata_csv=str(root / "metadata.csv"))
    )
    metadata.build_patient_tables(dcfg)
    harmonize_patient(dcfg, "P1")
    return dcfg


def _read(c):
    return pd.read_parquet(Paths.from_config(c).windows("P1"))


def test_stage2_end_to_end(cfg_pilot, tmp_path):
    # 150 s: 60 s normal, 30 s of near-silence (suppressed), 60 s normal
    c = _dataset(tmp_path, cfg_pilot, [(60, 15.0), (30, 0.8), (60, 15.0)])
    stage2.run(c, "P1")
    t = _read(c)
    assert list(t.columns) == list(window_columns(["theta_alpha", "delta"]))
    assert t["window_id"].tolist() == list(range(7))
    assert t["scale"].tolist() == ["primary"] * 2 + ["variability"] * 5
    p, v = t[t["scale"] == "primary"], t[t["scale"] == "variability"]
    assert p["start_s"].tolist() == [0, 60] and v["start_s"].tolist() == [0, 30, 60, 90, 120]
    assert v["background_class"].tolist() == [
        "continuous",
        "continuous",
        "suppressed",
        "continuous",
        "continuous",
    ]
    assert (
        p["background_class"].iloc[0] == "continuous"
        and 0.4 < p["suppression_fraction"].iloc[1] < 0.6
    )
    # suppressed EEG is data: every window is usable in both bands
    assert t["is_valid"].all() and t["usable_theta_alpha"].all() and t["usable_delta"].all()
    assert (t["artifact_flags"] == "").all() and (t["days_from_arrest"] == 2).all()
    assert p["n_subepochs_theta_alpha"].tolist() == [59, 59] and p["k_theta_alpha"].tolist() == [
        50,
        50,
    ]
    assert p["k_delta"].tolist() == [24, 24] and v["k_theta_alpha"].tolist() == [24] * 5
    assert (p["clean_mask_theta_alpha"] == "1" * 59).all() and (
        v["clean_mask_delta"] == "1" * 14
    ).all()
    assert (t["sedation_status"] == "unknown").all()


def test_stage2_flags_a_flat_channel_per_subepoch(cfg_pilot, tmp_path):
    # a disconnected electrode from 45 s to 105 s
    rng = np.random.default_rng(5)
    c = _dataset(tmp_path, cfg_pilot, [(150, 15.0)])
    x = rng.normal(0, 15.0, (19, 256 * 150))
    x[3, 256 * 45 : 256 * 105] = 7.0
    sig = [(lab, 256.0, x[i]) for i, lab in enumerate(LABELS_OLD)] + [
        ("EKG", 256.0, rng.normal(size=x.shape[1]))
    ]
    write_edf(tmp_path / "ds" / "R0.edf", sig)
    harmonize_patient(c, "P1")
    stage2.run(c, "P1")
    t = _read(c)
    p, v = t[t["scale"] == "primary"], t[t["scale"] == "variability"]
    # 0-60 s: only the last 15 s are bad, yet 15 of 59 flagged sub-epochs leave 44 < K = 50
    first = str_to_mask(p["clean_mask_theta_alpha"].iloc[0])
    assert first[:44].all() and not first[44:].any()
    assert p["usable_theta_alpha"].tolist() == [False, False] and not p["is_valid"].any()
    assert v["usable_theta_alpha"].tolist() == [True, False, False, False, True]
    assert v["artifact_flags"].tolist() == ["", "flatline", "flatline", "flatline", ""]


def test_stage2_lower_fraction_keeps_partly_flagged_windows(cfg_pilot, tmp_path):
    c = _dataset(tmp_path, _cfg(cfg_pilot, clean_subepoch_fraction=0.75), [(60, 15.0)])
    x = np.random.default_rng(5).normal(0, 15.0, (19, 256 * 60))
    x[2, 256 * 50 : 256 * 50 + 51] = 900.0  # a 0.2 s artifact at 50 s (survives resampling)
    sig = [(lab, 256.0, x[i]) for i, lab in enumerate(LABELS_OLD)] + [
        ("EKG", 256.0, np.zeros(x.shape[1]))
    ]
    write_edf(tmp_path / "ds" / "R0.edf", sig)
    harmonize_patient(c, "P1")
    stage2.run(c, "P1")
    p = _read(c).query("scale == 'primary'")
    assert p["k_theta_alpha"].iloc[0] == 44 and p["n_clean_theta_alpha"].iloc[0] == 57
    assert p["is_valid"].iloc[0] and p["artifact_flags"].iloc[0] == "extreme_amplitude"


# ---- channel rule for suppression (decision background_channel_rule) ---------------------------
def test_channel_rules_tolerate_a_few_active_channels(cfg_pilot):
    bg = cfg_pilot.windows.background
    x = _eeg(amp=0.8)
    x[7] = _eeg(amp=30.0, seed=2)[7]  # one active channel
    assert classify_background(x, FS, bg, "all") == "continuous"
    assert classify_background(x, FS, bg, "75pct") == "suppressed"
    assert classify_background(x, FS, bg, "median") == "suppressed"
    x[:10] = _eeg(amp=30.0, seed=3)[:10]  # activity in 10 of 19 channels is not suppression
    assert classify_background(x, FS, bg, "median") == "continuous"


def test_ecg_at_a_high_heart_rate_hides_suppression_from_the_all_channel_rule(cfg_pilot):
    bg = cfg_pilot.windows.background
    t = np.arange(3840) / FS
    ecg = sum(15 * np.exp(-(((t - b) / 0.012) ** 2)) for b in np.arange(0.3, 30, 60 / 110))
    x = _eeg(amp=0.8)
    x[[7, 11, 12, 16]] += ecg  # T7 T8 P7 P8
    x = x - x.mean(axis=0, keepdims=True)  # average reference
    assert classify_background(x, FS, bg, "all") == "continuous"
    assert classify_background(x, FS, bg, "75pct") == "suppressed"
    assert median_channel_rms_uv(x) < 2.5


def test_stage2_stores_every_channel_rule_and_amplitude(cfg_pilot, tmp_path):
    c = _dataset(tmp_path, _cfg(cfg_pilot, background_channel_rule="median"), [(60, 15.0), (60, 0.8)])
    stage2.run(c, "P1")
    p = _read(c).query("scale == 'primary'")
    assert (p["background_channel_rule"] == "median").all()
    assert p["background_class"].tolist() == p["background_class_median"].tolist() == ["continuous", "suppressed"]
    assert p["suppression_fraction"].tolist() == p["suppression_fraction_median"].tolist()
    for r in ("all", "75pct", "median"):
        assert p[f"suppression_fraction_{r}"].iloc[1] > 0.9
    assert p["amplitude_rms_uv"].iloc[1] < 2.5 < p["amplitude_rms_uv"].iloc[0]
