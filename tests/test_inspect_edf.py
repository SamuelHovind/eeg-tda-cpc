"""The EDF inspector must summarise structure and leak no identifying header content."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "inspect_edf_structure.py"
spec = importlib.util.spec_from_file_location("inspect_edf_structure", SCRIPT)
inspect_edf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inspect_edf)


def write_edf(
    path: Path,
    labels: list[str],
    fs: list[int],
    n_records: int = 10,
    rec_dur: int = 1,
    reserved: str = "",
    patient: str = "SECRET-PATIENT 123",
    recording: str = "SECRET-RECORDING",
    dim: str = "uV",
) -> None:
    ns = len(labels)

    def pad(s: str, n: int) -> bytes:
        return s.encode("ascii")[:n].ljust(n)

    nsamp = [f * rec_dur for f in fs]
    head = (
        pad("0", 8) + pad(patient, 80) + pad(recording, 80) + pad("01.02.03", 8) + pad("04.05.06", 8)
        + pad(str(256 * (ns + 1)), 8) + pad(reserved, 44) + pad(str(n_records), 8)
        + pad(str(rec_dur), 8) + pad(str(ns), 4)
    )  # fmt: skip
    sig = b"".join(pad(x, 16) for x in labels) + b"".join(pad("", 80) for _ in labels)
    sig += b"".join(pad(dim, 8) for _ in labels)
    sig += b"".join(pad("-3200", 8) for _ in labels) + b"".join(pad("3200", 8) for _ in labels)
    sig += b"".join(pad("-32768", 8) for _ in labels) + b"".join(pad("32767", 8) for _ in labels)
    sig += b"".join(pad("HP:0.5Hz LP:70Hz", 80) for _ in labels)
    sig += b"".join(pad(str(n), 8) for n in nsamp) + b"".join(pad("", 32) for _ in labels)
    data = b"\x00\x00" * (sum(nsamp) * n_records)
    path.write_bytes(head + sig + data)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    eeg = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
    extras = ["EKG", "EMG1", "A1", "A2", "MK"]
    write_edf(tmp_path / "a.edf", eeg + extras, [256] * 19 + [256, 512, 256, 256, 1], n_records=3600)
    write_edf(tmp_path / "b.edf", eeg + extras, [256] * 19 + [256, 512, 256, 256, 1], n_records=7200)
    write_edf(
        tmp_path / "c.edf", eeg + ["EDF Annotations"], [200] * 19 + [60], n_records=60, reserved="EDF+C"
    )
    (tmp_path / "broken.edf").write_bytes(b"not an edf")
    return tmp_path


def test_summary_structure(folder: Path, capsys):
    assert inspect_edf.main([str(folder)]) == 0
    out = capsys.readouterr().out
    assert "Files read: 3   unreadable: 1" in out
    assert "EDF+C: 1" in out
    assert "'EDF Annotations' channel: 1" in out
    assert "Duration per file (h): min 0.02, median 1.00, max 2.00" in out
    assert "[layout 1] 2 files, 24 signals" in out
    assert "'EMG1': 2 files; fs=['512']" in out
    assert "HP:0.5Hz LP:70Hz" in out


def test_no_identifying_content_in_output(folder: Path, capsys):
    inspect_edf.main([str(folder)])
    out = capsys.readouterr().out
    for secret in ["SECRET", "01.02.03", "04.05.06", "a.edf", "broken"]:
        assert secret not in out
    assert "Non-empty patient field: 3 files" in out  # counted, never printed


def test_unknown_record_count_inferred_from_size(tmp_path: Path):
    p = tmp_path / "x.edf"
    write_edf(p, ["Fp1"], [100], n_records=5)
    raw = bytearray(p.read_bytes())
    raw[236:244] = b"-1".ljust(8)
    p.write_bytes(bytes(raw))
    h = inspect_edf.parse_header(p)
    assert h["n_records"] == 5


def test_truncated_file_flagged(tmp_path: Path):
    p = tmp_path / "x.edf"
    write_edf(p, ["Fp1"], [100], n_records=5)
    p.write_bytes(p.read_bytes()[:-400])
    assert inspect_edf.parse_header(p)["truncated"] is True
