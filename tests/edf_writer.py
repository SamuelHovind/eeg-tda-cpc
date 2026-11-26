"""Write small EDF / EDF+C files for tests (int16 samples, 1 s records by default)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from eegtda.utils.compat import zip_strict


def _pad(text: str, n: int) -> bytes:
    return text.encode("ascii")[:n].ljust(n)


def write_edf(
    path: Path,
    signals: list[tuple[str, float, np.ndarray]],
    *,
    dim: str = "uV",
    record_duration_s: float = 1.0,
    edf_plus: bool = False,
    pmin_pmax: tuple[float, float] | None = None,
) -> Path:
    """signals: (label, sampling_rate_hz, physical samples). All signals must span the same time."""
    sigs = list(signals)
    if edf_plus:
        sigs.append(("EDF Annotations", 0.0, np.zeros(0)))
    ns = len(sigs)
    n_per = []
    for label, fs, _x in sigs:
        n_per.append(60 if label == "EDF Annotations" else int(round(fs * record_duration_s)))
    n_rec = int(np.ceil(max(len(x) / (fs * record_duration_s) for _, fs, x in signals if fs > 0)))

    head = bytearray()
    head += _pad("0", 8) + _pad("X X X X", 80) + _pad("Startdate X X X X", 80)
    head += _pad("01.01.00", 8) + _pad("10.00.00", 8) + _pad(str(256 * (ns + 1)), 8)
    head += _pad("EDF+C" if edf_plus else "", 44) + _pad(str(n_rec), 8)
    head += _pad(f"{record_duration_s:g}", 8) + _pad(str(ns), 4)

    cal = []
    for label, _, x in sigs:
        if label == "EDF Annotations":
            cal.append((-1.0, 1.0))
        elif pmin_pmax is not None:
            cal.append(pmin_pmax)
        else:
            m = float(np.max(np.abs(x))) * 1.01 + 1e-6
            cal.append((-m, m))
    for field_width, values in (
        (16, [s[0] for s in sigs]),
        (80, [""] * ns),
        (8, ["" if s[0] == "EDF Annotations" else dim for s in sigs]),
        (8, [f"{c[0]:.6g}" for c in cal]),
        (8, [f"{c[1]:.6g}" for c in cal]),
        (8, ["-32768"] * ns),
        (8, ["32767"] * ns),
        (80, [""] * ns),
        (8, [str(n) for n in n_per]),
        (32, [""] * ns),
    ):
        for v in values:
            head += _pad(v, field_width)

    rec = np.zeros((n_rec, sum(n_per)), dtype="<i2")
    off = 0
    for (label, _, x), n, (pmin, pmax) in zip_strict(sigs, n_per, cal):
        if label != "EDF Annotations":
            dig = np.round((np.asarray(x) - pmin) / (pmax - pmin) * 65535 - 32768).clip(-32768, 32767)
            buf = np.zeros(n_rec * n)
            buf[: len(dig)] = dig
            rec[:, off : off + n] = buf.reshape(n_rec, n)
        off += n
    path = Path(path)
    path.write_bytes(bytes(head) + rec.tobytes())
    return path
