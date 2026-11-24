"""Anti-aliased resampling of one long channel, in chunks, with a filter designed for the band
of interest rather than scipy's default.

Aliasing: content at frequency f in [target/2, target] folds to target - f. Everything that folds
into the analysis band (<= `passband_hz`) comes from f >= target - passband_hz, so the FIR is
specified as flat up to `passband_hz` and `stop_atten_db` down from `target - passband_hz` on. For
the default 128 Hz target and 45 Hz band that is a transition from 45 to 83 Hz, wider than scipy's
default (which is centred on the new Nyquist and only about 50 dB down).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import firwin, kaiserord, resample_poly

from eegtda.preprocessing.edf import EdfFile


class ResampleError(ValueError):
    """The rate cannot be converted to the target by an integer-ratio polyphase filter."""


def rational_ratio(target_hz: float, source_hz: float, max_denominator: int = 4096) -> tuple[int, int]:
    """(up, down) with up/down == target/source exactly (to 1e-9), or raise."""
    r = Fraction(target_hz).limit_denominator(1000) / Fraction(source_hz).limit_denominator(1000)
    r = r.limit_denominator(max_denominator)
    if abs(float(r) - target_hz / source_hz) > 1e-9:
        raise ResampleError(f"no integer ratio from {source_hz:g} Hz to {target_hz:g} Hz")
    return r.numerator, r.denominator


def antialias_taps(up: int, down: int, source_hz: float, target_hz: float, passband_hz: float,
                   stop_atten_db: float = 80.0) -> np.ndarray:  # fmt: skip
    """Linear-phase low-pass FIR at the up-sampled rate source_hz * up, DC gain 1 (scipy's
    resample_poly applies the factor `up` itself)."""
    fs_up = source_hz * up
    stop_hz = target_hz - passband_hz
    if stop_hz <= passband_hz:
        raise ResampleError("target rate must exceed twice the upper band edge")
    if up == 1 and down == 1:
        return np.array([1.0])
    ntaps, beta = kaiserord(stop_atten_db, (stop_hz - passband_hz) / (fs_up / 2))
    ntaps += (ntaps + 1) % 2  # odd length: integer group delay
    return firwin(ntaps, (passband_hz + stop_hz) / 2, window=("kaiser", beta), fs=fs_up)


def flat_bins(x: np.ndarray, bin_n: int, max_change_fraction: float = 0.01) -> np.ndarray:
    """True for every bin of `bin_n` native samples in which at most `max_change_fraction` of the
    samples differ from their predecessor: a disconnected or saturated channel, found from the
    raw sample values, so the quantisation step of the amplifier does not matter."""
    n_full = x.size // bin_n
    out = []
    if n_full:
        arr = x[: n_full * bin_n].reshape(n_full, bin_n)
        out.append((np.diff(arr, axis=1) != 0).sum(axis=1) <= max_change_fraction * (bin_n - 1))
    rest = x[n_full * bin_n :]
    if rest.size:
        out.append(np.array([(np.diff(rest) != 0).sum() <= max_change_fraction * max(rest.size - 1, 1)]))
    return np.concatenate(out) if out else np.empty(0, dtype=bool)


def resample_channel(edf: EdfFile, label: str, scale: float, target_hz: float, passband_hz: float,
                     chunk_s: float = 300.0, margin_s: float = 5.0,
                     flat_out: list[np.ndarray] | None = None, flat_bin_s: float = 5.0) -> np.ndarray:  # fmt: skip
    """The whole channel at `target_hz`, float32, multiplied by `scale` (unit -> uV).

    Chunked so a 24 h file at 2000 Hz never sits in memory at its native rate. Each chunk carries
    `margin_s` of real signal on both sides (reflected at the file ends) and the margin is cut off
    after filtering, so chunk joins are exact up to the filter's tail.

    If `flat_out` is a list, one boolean array per chunk is appended to it (see `flat_bins`), for
    consecutive bins of `flat_bin_s` seconds of the native signal. `chunk_s` must be a multiple of
    `flat_bin_s` for the bins to line up across chunks.
    """
    fs = edf.sampling_rate(label)
    n = edf.n_samples(label)
    if n == 0:
        return np.empty(0, dtype=np.float32)
    up, down = rational_ratio(target_hz, fs)
    taps = antialias_taps(up, down, fs, target_hz, passband_hz)
    step = max(int(round(chunk_s * fs / down)), 1) * down  # multiples of `down` keep chunks aligned
    margin = int(np.ceil(margin_s * fs / down)) * down
    margin_out = margin // down * up
    out: list[np.ndarray] = []
    for s in range(0, n, step):
        e = min(s + step, n)
        a, b = s - margin, e + margin
        x = edf.read_samples(label, a, b).astype(np.float64) * scale
        if flat_out is not None:
            lo = s - max(a, 0)
            flat_out.append(flat_bins(x[lo : lo + (e - s)], int(round(flat_bin_s * fs))))
        pad_l, pad_r = max(0, -a), max(0, b - n)
        if pad_l or pad_r:  # reflect at the file ends so the filter sees no artificial step
            x = np.pad(x, (pad_l, pad_r), mode="reflect" if x.size > 1 else "edge")
        y = resample_poly(x, up, down, window=taps) if (up, down) != (1, 1) else x
        n_keep = -(-(e - s) * up // down)  # ceil
        out.append(y[margin_out : margin_out + n_keep].astype(np.float32))
    return np.concatenate(out)
