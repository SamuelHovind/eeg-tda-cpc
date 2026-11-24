import numpy as np
import pytest

from eegtda.preprocessing.edf import EdfError, EdfFile

from .edf_writer import write_edf


def _signals(seed=0):
    rng = np.random.default_rng(seed)
    t256 = np.arange(256 * 20) / 256
    t500 = np.arange(500 * 20) / 500
    return {
        "Fp1": (256.0, 40 * np.sin(2 * np.pi * 10 * t256) + rng.normal(0, 2, t256.size)),
        "O1": (500.0, 25 * np.sin(2 * np.pi * 6 * t500)),
        "Rate": (1.0, np.linspace(0, 100, 20)),
    }


def test_header_and_per_channel_rates(tmp_path):
    sig = _signals()
    p = write_edf(tmp_path / "a.edf", [(k, fs, x) for k, (fs, x) in sig.items()], edf_plus=True)
    f = EdfFile(p)
    assert f.variant == "EDF+C" and f.n_records == 20 and f.duration_s == 20.0
    assert f.labels == ["Fp1", "O1", "Rate"]  # annotation channel hidden
    assert [f.sampling_rate(k) for k in f.labels] == [256.0, 500.0, 1.0]
    assert not f.truncated


def test_samples_match_to_quantisation(tmp_path):
    sig = _signals()
    p = write_edf(tmp_path / "a.edf", [(k, fs, x) for k, (fs, x) in sig.items()])
    f = EdfFile(p)
    for label, (_fs, x) in sig.items():
        y = f.read(label)
        assert y.shape == x.shape and y.dtype == np.float32
        step = (x.max() - x.min()) / 65535 * 1.02
        assert np.max(np.abs(y - x)) <= 2 * step + 1e-4


def test_time_span_is_exact(tmp_path):
    sig = _signals()
    p = write_edf(tmp_path / "a.edf", [(k, fs, x) for k, (fs, x) in sig.items()])
    f = EdfFile(p)
    full = f.read("Fp1")
    part = f.read("Fp1", 3.5, 7.25)
    assert part.size == int(round(3.75 * 256))
    assert np.array_equal(part, full[int(3.5 * 256) : int(3.5 * 256) + part.size])
    assert f.read("O1", 18.0, 99.0).size == 2 * 500  # clipped to the file
    assert f.read("O1", 30.0, 40.0).size == 0


def test_truncated_file_uses_available_records(tmp_path):
    sig = _signals()
    p = write_edf(tmp_path / "a.edf", [(k, fs, x) for k, (fs, x) in sig.items()])
    data = p.read_bytes()
    rec_bytes = 2 * (256 + 500 + 1)
    p.write_bytes(data[: len(data) - 5 * rec_bytes - 7])  # lose 5 records and half of one
    f = EdfFile(p)
    assert f.truncated and f.n_records == 14
    assert f.read("Fp1").size == 14 * 256


def test_errors(tmp_path):
    (tmp_path / "x.edf").write_bytes(b"short")
    with pytest.raises(EdfError):
        EdfFile(tmp_path / "x.edf")
    sig = _signals()
    f = EdfFile(write_edf(tmp_path / "a.edf", [(k, fs, x) for k, (fs, x) in sig.items()], edf_plus=True))
    with pytest.raises(EdfError):
        f.read("nope")
    with pytest.raises(EdfError):
        f.read("EDF Annotations")
