"""Shared helpers for the Stage 7 pilot tests: inputs per pilot patient, and aggregate statistics.

Every test reads the same windows Stage 4 used (`selected_window_id`: all usable windows, for the
window-mean readouts; `static_window_id`: the fixed subset behind the patient-mean readouts,
`PatientInputs.z_static`), so pilot numbers describe the readouts that Stage 9 would test. Nothing here reads outcomes; results are aggregates only.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.topology.stage import settings

MIN_CELL = 5  # counts below this are masked in anything that leaves the secure side


@dataclass
class PatientInputs:
    """One pilot patient's Stage 4 windows (primary band)."""

    z: np.ndarray  # (W, E) edge vectors
    halves: np.ndarray | None  # (W, 2, E) first/second-half sub-epoch estimates, or None
    surrogates: np.ndarray | None  # (W, S, E), or None
    topology: dict[str, np.ndarray]  # the patient's Stage 4 file
    windows: object | None = None  # Stage 2/3 window table rows of these windows (pandas), if read
    patient_id: str = ""  # internal only (joins Stage 6 covariates); never written to results
    noise: dict[str, float] | None = None  # Stage 6 nu_* covariates, if read
    benchmarks: dict[str, float] | None = None  # Stage 6 bm_* classical measures, if read
    static_idx: np.ndarray | None = None  # rows of z behind the static (patient-mean) readouts

    @property
    def z_static(self) -> np.ndarray:
        """Edge vectors of the static windows (Stage 4 static_window_id; all rows if absent)."""
        return self.z if self.static_idx is None else self.z[self.static_idx]


def pilot_inputs(
    cfg: Config, patient_ids: list[str], with_windows: bool = False, with_noise: bool = False
) -> Iterator[PatientInputs]:
    """Yield the inputs of every pilot patient that has a Stage 4 file (others are skipped)."""
    paths = Paths.from_config(cfg)
    band = settings(cfg)["band"]
    for pid in patient_ids:
        topo_f, conn_f = paths.topology(pid), paths.connectivity(pid)
        if not topo_f.exists() or not conn_f.exists():
            continue
        with np.load(topo_f) as t:
            topology = {k: t[k] for k in t.files}
        with np.load(conn_f) as c:
            conn = {k: c[k] for k in c.files}
        wid = np.asarray(conn.get("window_id", np.arange(len(conn[f"z_{band}"]))))
        row = {int(w): i for i, w in enumerate(wid)}
        idx = np.array([row[int(w)] for w in topology["selected_window_id"]], dtype=int)
        halves = conn.get(f"z_{band}_halves")
        surr = conn.get(f"surrogates_{band}")
        windows = None
        if with_windows:
            import pandas as pd

            table = pd.read_parquet(paths.windows(pid))
            windows = table.set_index("window_id").loc[
                [int(w) for w in topology["selected_window_id"]]
            ]
        noise = benchmarks = None
        if with_noise and paths.patient_benchmarks(pid).exists():
            import pandas as pd

            bm = pd.read_parquet(paths.patient_benchmarks(pid)).iloc[0]
            noise = {str(k): float(bm[k]) for k in bm.index if str(k).startswith("nu_")}
            benchmarks = {str(k): float(bm[k]) for k in bm.index if str(k).startswith("bm_")}
        yield PatientInputs(
            z=np.asarray(conn[f"z_{band}"], dtype=float)[idx],
            halves=None if halves is None else np.asarray(halves, dtype=float)[idx],
            surrogates=None if surr is None else np.asarray(surr, dtype=float)[idx],
            topology=topology,
            windows=windows,
            patient_id=pid,
            noise=noise,
            benchmarks=benchmarks,
            static_idx=_static_idx(topology),
        )


def _static_idx(topology: dict[str, np.ndarray]) -> np.ndarray | None:
    if "static_window_id" not in topology:
        return None
    at = {int(w): i for i, w in enumerate(topology["selected_window_id"])}
    return np.array([at[int(w)] for w in topology["static_window_id"]], dtype=int)


class Progress:
    """Logs 'label: patient i/n (elapsed, about ... left)' at most every `every_s` seconds (and for
    the first and the last patient), so a long Stage 7 test shows that it is moving. No IDs."""

    def __init__(self, label: str, n: int, every_s: float = 20.0) -> None:
        from eegtda.utils.logging import get_logger

        self.label, self.n, self.every_s = label, int(n), float(every_s)
        self.t0 = self.last = time.monotonic()
        self.log = get_logger("pilot.progress")

    def step(self, i: int) -> None:
        """Call after patient i (0-based) is done."""
        now = time.monotonic()
        done = i + 1
        if done in (1, self.n) or now - self.last >= self.every_s:
            el = now - self.t0
            left = el / done * (self.n - done) if done else float("nan")
            self.log.info("%s: patient %d/%d (%.0f s, about %.0f s left)", self.label, done, self.n,
                          el, left)  # fmt: skip
            self.last = now


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson interval of a proportion k / n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate(hits: ArrayLike) -> dict[str, float | int]:
    """Share of True with its Wilson interval and the number of replicates."""
    hits = np.asarray(hits, dtype=bool).ravel()
    lo, hi = wilson(int(hits.sum()), hits.size)
    return {
        "rate": float(hits.mean()) if hits.size else float("nan"),
        "ci_low": lo,
        "ci_high": hi,
        "n": int(hits.size),
    }


def mean_se(v: np.ndarray) -> dict[str, float | int]:
    v = np.asarray(v, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if not v.size:
        return {"mean": float("nan"), "se": float("nan"), "n": 0}
    se = float(v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else float("nan")
    return {"mean": float(v.mean()), "se": se, "n": int(v.size)}


def quantiles(
    v: np.ndarray, qs: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)
) -> dict[str, float]:
    v = np.asarray(v, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if v.size < MIN_CELL:  # too few values to summarise without revealing them
        return {f"q{int(q * 100)}": float("nan") for q in qs} | {"n": int(v.size)}
    return {f"q{int(q * 100)}": float(x) for q, x in zip(qs, np.quantile(v, qs))} | {
        "n": int(v.size)
    }
