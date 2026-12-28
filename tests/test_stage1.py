"""Stage 1: resampling, filtering and file output on synthetic EDFs (no patient data)."""

import dataclasses
import json

import numpy as np
import pytest
from scipy.signal import welch

from eegtda.cohort import metadata
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.preprocessing.channels import map_channel_names
from eegtda.preprocessing.edf import EdfFile
from eegtda.preprocessing.harmonize import (
    HarmonizeError,
    apply_reference,
    harmonize_patient,
    harmonize_recording,
    load_harmonized,
)
from eegtda.preprocessing.resample import (
    ResampleError,
    antialias_taps,
    rational_ratio,
    resample_channel,
)
from eegtda.schemas import CHANNELS_1020, NEIGHBOURS_1020

from .edf_writer import write_edf


def _tone(rate, seconds, parts):
    t = np.arange(int(rate * seconds)) / rate
    return sum(a * np.sin(2 * np.pi * f * t) for f, a in parts)


def _amp(y, fs, f0):
    """Amplitude of the f0 component by least-squares sine/cosine fit."""
    t = np.arange(len(y)) / fs
    design = np.column_stack([np.sin(2 * np.pi * f0 * t), np.cos(2 * np.pi * f0 * t)])
    coef, *_ = np.linalg.lstsq(design, np.asarray(y, dtype=np.float64), rcond=None)
    return float(np.hypot(*coef))


@pytest.mark.parametrize("rate", [256, 500, 512, 1000, 1024, 2000, 2048])
def test_every_dataset_rate_has_an_integer_ratio(rate):
    up, down = rational_ratio(128.0, float(rate))
    assert up / down == pytest.approx(128 / rate)
    assert antialias_taps(up, down, float(rate), 128.0, 45.0).size % 2 == 1


def test_non_integer_ratio_is_refused():
    with pytest.raises(ResampleError):
        rational_ratio(128.0, 333.3217)


@pytest.mark.parametrize("rate", [256, 500, 1000, 2048])
def test_passband_kept_and_aliases_removed(tmp_path, rate):
    # 10 and 20 Hz must survive; 100 Hz would fold to 28 Hz and 110 Hz to 18 Hz at 128 Hz
    x = _tone(rate, 60, [(10, 30.0), (20, 15.0), (100, 40.0), (110, 40.0)])
    edf = EdfFile(write_edf(tmp_path / "a.edf", [("Fp1", float(rate), x)]))
    y = resample_channel(edf, "Fp1", 1.0, 128.0, passband_hz=45.0)
    assert y.size == 60 * 128
    mid = y[10 * 128 : -10 * 128]
    assert _amp(mid, 128, 10) == pytest.approx(30.0, rel=0.03)
    assert _amp(mid, 128, 20) == pytest.approx(15.0, rel=0.03)
    for alias in (28, 18):
        assert _amp(mid, 128, alias) < 0.03  # >60 dB below the 40 uV input tones


def test_chunk_joins_are_invisible(tmp_path):
    rng = np.random.default_rng(0)
    x = _tone(500, 120, [(8, 20.0)]) + rng.normal(0, 3, 500 * 120)
    edf = EdfFile(write_edf(tmp_path / "a.edf", [("Fp1", 500.0, x)]))
    whole = resample_channel(edf, "Fp1", 1.0, 128.0, 45.0, chunk_s=1e6)
    chunked = resample_channel(edf, "Fp1", 1.0, 128.0, 45.0, chunk_s=7.0, margin_s=3.0)
    assert whole.shape == chunked.shape
    assert np.max(np.abs(whole - chunked)) < 0.02  # quantisation-level, no step at the joins


def test_unit_scaling_to_microvolts(tmp_path):
    x = _tone(256, 30, [(10, 0.020)])  # 20 uV expressed in mV
    edf = EdfFile(write_edf(tmp_path / "a.edf", [("Fp1", 256.0, x)], dim="mV"))
    y = resample_channel(edf, "Fp1", 1000.0, 128.0, 45.0)
    assert _amp(y[640:-640], 128, 10) == pytest.approx(20.0, rel=0.03)


def test_reference_schemes():
    assert all(set(v) <= set(CHANNELS_1020) for v in NEIGHBOURS_1020.values())
    for c, nb in NEIGHBOURS_1020.items():  # symmetric adjacency
        assert all(c in NEIGHBOURS_1020[n] for n in nb), c
    rng = np.random.default_rng(1)
    d = rng.normal(size=(19, 500))
    avg = apply_reference(d, "average")
    assert np.allclose(avg.mean(axis=0), 0, atol=1e-12)
    common = rng.normal(size=500)
    assert np.allclose(apply_reference(d + common, "average"), avg)  # common signal removed
    assert np.allclose(apply_reference(d + common, "laplacian"), apply_reference(d, "laplacian"))
    with pytest.raises(ValueError):
        apply_reference(d, "nope")


# ---- whole-recording behaviour ------------------------------------------------------------
LABELS_OLD = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]


def _recording(path, rate, labels=None, seconds=40, extra=True, **kw):
    rng = np.random.default_rng(3)
    sig = [(lab, float(rate), 20 * rng.normal(size=int(rate * seconds))) for lab in (labels or LABELS_OLD)]
    if extra:
        sig += [("EKG", float(rate), rng.normal(size=int(rate * seconds))), ("Rate", 1.0, np.arange(seconds, dtype=float))]
    return write_edf(path, sig, **kw)


def test_recording_is_harmonized_and_described(cfg: Config, tmp_path):
    p = _recording(tmp_path / "a.edf", 500, edf_plus=True)
    meta = harmonize_recording(cfg, p, tmp_path / "out" / "a.npy", tmp_path / "out" / "a.json")
    data = np.load(tmp_path / "out" / "a.npy")
    assert data.shape == (19, 40 * 128) and data.dtype == np.float32 and np.isfinite(data).all()
    assert meta["channels"] == list(CHANNELS_1020)  # T3 -> T7 etc. in canonical order
    assert meta["source_rate_hz"] == [500.0] and meta["reference"].startswith("recording")
    assert json.loads((tmp_path / "out" / "a.json").read_text()) == meta
    # band-pass: nothing left below 0.5 Hz or at the mains frequencies
    f, pxx = welch(data[0], fs=128, nperseg=1024)
    assert pxx[(f > 49) & (f < 51)].max() < 0.02 * pxx[(f > 5) & (f < 30)].mean()


def test_incomplete_layout_is_refused(cfg: Config, tmp_path):
    p = _recording(tmp_path / "a.edf", 256, labels=LABELS_OLD[:8])
    with pytest.raises(HarmonizeError) as e:
        harmonize_recording(cfg, p, tmp_path / "a.npy", tmp_path / "a.json")
    assert e.value.reason == "incomplete_layout"
    assert not (tmp_path / "a.npy").exists()


def test_ref_suffixed_labels_are_mapped(cfg: Config, tmp_path):
    p = _recording(tmp_path / "a.edf", 256, labels=[f"{c}-Ref" for c in LABELS_OLD])
    harmonize_recording(cfg, p, tmp_path / "a.npy", tmp_path / "a.json")
    assert map_channel_names(["F3-Ref"], cfg.dataset.channel_aliases) == {"F3-Ref": "F3"}


def test_patient_stage_skips_and_counts(cfg: Config, tmp_path, caplog):
    root = tmp_path / "ds"
    root.mkdir()
    import pandas as pd

    rows = []
    for i, (rate, labels) in enumerate([(256, None), (500, None), (500, LABELS_OLD[:8])]):
        rec = f"R{i}"
        p = _recording(root / f"{rec}.edf", rate, labels=labels)
        ed = EdfFile(p)
        (root / f"{rec}.json").write_text(json.dumps({"channels": [
            {"label": s.label, "physical_dimension": s.dim, "sample_count": ed.n_samples(s.label),
             "sampling_rate_hz": ed.sampling_rate(s.label)} for s in ed.signals if not s.is_annotation]}))  # fmt: skip
        rows.append({"edf_file": f"{rec}.edf", "json_file": f"{rec}.json", "recording_key": rec, "patient_key": "P1",
                     "edf_sequence": 1, "sex": "male", "cpc_discharge": 3, "days_from_arrest": 1 + i % 2,
                     "recording_duration_seconds": 40})  # fmt: skip
    pd.DataFrame(rows).to_csv(root / "metadata.csv", index=False)
    dcfg = dataclasses.replace(cfg, dataset=dataclasses.replace(cfg.dataset, metadata_csv=str(root / "metadata.csv")))
    metadata.build_patient_tables(dcfg)

    written = harmonize_patient(dcfg, "P1")
    assert [p.stem for p in written] == ["R0", "R1"]  # file_order; the 8-channel file is skipped
    assert "incomplete_layout" in caplog.text and "R2" not in caplog.text  # reason counted, id not logged
    data, meta = load_harmonized(dcfg, "R0")
    assert data.shape == (19, 40 * 128) and meta["source_rate_hz"] == [256.0]
    assert Paths.from_config(dcfg).harmonized("R0").suffix == ".npy"


# ---- QC series written next to the harmonized signal ---------------------------------------
def test_flat_bins_use_raw_sample_values():
    from eegtda.preprocessing.resample import flat_bins

    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 1000), np.full(1000, 3.0), rng.normal(0, 1, 1000)])
    assert flat_bins(x, 1000).tolist() == [False, True, False]
    assert flat_bins(np.round(rng.normal(0, 0.2, 1000) / 0.15) * 0.15, 1000).tolist() == [False]  # coarse steps, not flat
    assert flat_bins(np.full(300, 1.0), 1000).tolist() == [True]  # partial last bin


def test_mains_noise_is_measured_as_a_share_and_in_microvolts():
    from eegtda.preprocessing.harmonize import mains_series

    t = np.arange(128 * 20) / 128
    quiet = np.random.default_rng(0).normal(size=t.size) * 2
    share, uv = mains_series(quiet + 3 * np.sin(2 * np.pi * 50 * t), 128, [50.0])
    assert share.shape == uv.shape == (4,) and (share > 0.3).all()
    assert np.allclose(uv, 3 / np.sqrt(2), rtol=0.1)  # under mains_min_uv: left to the notch


def test_a_lost_drive_is_an_error_and_not_a_bad_file(cfg: Config, tmp_path):
    from eegtda.preprocessing.harmonize import HarmonizeError, harmonize_recording

    with pytest.raises(OSError):
        harmonize_recording(cfg, tmp_path / "gone.edf", tmp_path / "a.npy", tmp_path / "a.json")
    (tmp_path / "bad.edf").write_bytes(b"0" * 500)
    with pytest.raises(HarmonizeError):
        harmonize_recording(cfg, tmp_path / "bad.edf", tmp_path / "a.npy", tmp_path / "a.json")


def test_qc_and_time_of_day_are_written(cfg: Config, tmp_path):
    rng = np.random.default_rng(3)
    n = 256 * 40
    sig = [(lab, 256.0, 20 * rng.normal(size=n)) for lab in LABELS_OLD]
    sig[3] = (sig[3][0], 256.0, np.where(np.arange(n) // 256 >= 20, 5.0, sig[3][2]))  # F3 dead from 20 s
    t = np.arange(n) / 256
    sig[0] = (sig[0][0], 256.0, sig[0][2] + 80 * np.sin(2 * np.pi * 50 * t))  # mains on Fp1 only
    p = write_edf(tmp_path / "a.edf", sig)
    meta = harmonize_recording(cfg, p, tmp_path / "o" / "a.npy", tmp_path / "o" / "a.json")
    assert meta["start_time_of_day_s"] == 10 * 3600  # the test writer's header time 10.00.00
    qc = np.load(tmp_path / "o" / "a.qc.npz")
    assert qc["flat_fraction"].shape == (8,) and float(qc["bin_s"]) == 5.0
    assert np.allclose(qc["flat_fraction"], [0, 0, 0, 0, 1 / 19, 1 / 19, 1 / 19, 1 / 19])
    assert np.isfinite(qc["mains_ratio"]).all() and (qc["mains_ratio"] < 0.2).all()  # median over channels: one noisy channel is not enough
