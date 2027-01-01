"""Signal part of Milestone 1: loops of the signal over time, ONE ELECTRODE AT A TIME.

One dot is a moment of one electrode: its value now and at six later delays (7 numbers). Every
electrode gets its own cloud, full Vietoris-Rips filtration and H1 bars (delay.py has the shared
steps). The same is done for linear surrogates of the same stretch of signal, and each measure is
  data minus surrogates, averaged over the 19 electrodes and the segments.
A surrogate keeps the electrode's values and spectrum, so what a linear signal with the same spectrum
already gives is taken out. Two things are needed for that:
  ends       a surrogate treats the stretch as if it repeated, so a jump between its end and its start
             would become fast activity that the data do not have. Up to 1 s is cut from the ends, for
             data and surrogate alike, so that value and slope join (end matching, Schreiber and
             Schmitz 2000)
  alone      made from this electrode only; one phase shift shared by 19 electrodes spoils each spectrum
A small remainder is left; for the longest loop it mainly follows the slope of the spectrum.

Five main measures, tested together against CPC: number (of loops), longest (loop), total (persistence =
area under the Betti-1 curve), spread (standard deviation of the lengths) and place (mean birth: the radius at
which the loops open). Compared with them: entropy (persistent entropy) and landscape (area). For figures:
the Betti-1 curve, the image (loops per cell of birth x length) and the first LAYERS layers of the landscape.
Also reported: four without
subtraction (`_raw`), all 19 electrodes in one cloud (`all19_`, topology/delay.py), and longest and total
with every dot centred and scaled to length 1 (`_centred`), with the same surrogates. In made-up EEG the
centred ones saw repeating discharges better and strong rhythms worse, and rose with bursts.

A difference from the surrogates means "not a steady linear signal": bursts, discharges and artifacts
count too. In made-up patients burst suppression was most of what was left, so a finding is only read
as more than bursts if the measure is repeatable in patients with little suppression (milestone1.py).

  segments   n_segments per half, evenly spread over the clean 5 s segments that Stage 3 stored
  scaling    per electrode over all segments of the half; delay per electrode and half
  long       the longest loop again from 10 s pieces with a delay up to 0.48 s (`longest_10s`), for an exploratory test:
             better for slow rhythms, less repeatable in made-up patients
  points     150 per cloud (farthest-point sampling), bars in units of the cloud's median distance
"""

from __future__ import annotations

import numpy as np

from eegtda.topology import delay
from eegtda.topology.m1 import layers

STANDARD = ("number", "longest", "total", "spread", "place", "entropy", "landscape")  # the first five are the main measures
NAMES = ("total", "number", "entropy", "longest", "landscape", "spread", "place")  # order in the files
RAW = ("total", "number", "entropy", "longest")  # also reported without subtraction
CENTRED = ("longest", "total")  # also with every dot centred and scaled to length 1
ALL19 = tuple(f"all19_{c}" for c in delay.SUMMARIES)
MEASURES = (*NAMES, *(f"{c}_raw" for c in RAW), *(f"{c}_centred" for c in CENTRED), *ALL19)  # everything Milestone 1 reports
LONG_PIECE_S, LONG_DELAY, LONG_MIN = 10.0, 62, 6  # seconds; samples at 128 Hz; pieces needed per half
GRID = np.linspace(0.02, 1.5, 40)  # radius / median distance
IMAGE_BINS, BIRTH_STEP, LENGTH_STEP = 30, 0.05, 0.03  # cells of the image; the last cell also holds what lies beyond it
LANDSCAPE_GRID, LAYERS = np.linspace(0, 1.5, 61), 5
PICTURES = {"curve": (GRID.size,), "image": (IMAGE_BINS, IMAGE_BINS), "landscape_layers": (LAYERS, LANDSCAPE_GRID.size)}  # for figures
N_PICTURES = sum(int(np.prod(s)) for s in PICTURES.values())


def end_match(x: np.ndarray, longest_cut: int) -> np.ndarray:
    """The stretch of x (T,) that joins up best when repeated, at most `longest_cut` samples shorter."""
    cut = np.arange(0, longest_cut + 1, 2)
    a, b = cut[:, None], x.size - cut[None, :]  # start, end (exclusive)
    step = np.mean(np.diff(x) ** 2) + 1e-300
    jump = (x[a] - x[b - 1]) ** 2 / step
    slope = ((x[a + 1] - x[a]) - (x[b - 1] - x[b - 2])) ** 2 / step
    cost = np.where(a + cut[None, :] <= longest_cut, jump + slope, np.inf)
    i, j = np.unravel_index(cost.argmin(), cost.shape)
    return x[cut[i] : x.size - cut[j]]


def key(name: str) -> str:
    """Name of a measure in the Stage 4 file."""
    return "dl_" + name.removeprefix("all19_") if name.startswith("all19_") else f"e1_{name}"


def cloud(d: np.ndarray) -> np.ndarray:
    """NAMES, then PICTURES (flattened: Betti-1 curve on GRID, image, landscape), of one cloud."""
    med = float(np.median(d[np.triu_indices(len(d), 1)]))
    b = delay.bars(d) / med if med > 0 else np.empty((0, 2))
    if not len(b):
        return np.zeros(len(NAMES) + N_PICTURES)
    x = b[:, 1] - b[:, 0]
    p = x / x.sum()
    betti = ((b[:, :1] <= GRID) & (b[:, 1:] > GRID)).sum(axis=0)
    image = np.zeros((IMAGE_BINS, IMAGE_BINS))
    np.add.at(image, tuple(np.minimum(v // s, IMAGE_BINS - 1).astype(int) for v, s in ((b[:, 0], BIRTH_STEP), (x, LENGTH_STEP))), 1)
    return np.r_[x.sum(), len(x), -(p * np.log(p)).sum(), x.max(), (x**2).sum() / 4, x.std(), b[:, 0].mean(),
                 betti, image.ravel(), layers(b, LANDSCAPE_GRID, LAYERS).ravel()]  # fmt: skip


def clouds(y: np.ndarray, lag: int, dim: int, n_points: int) -> np.ndarray:
    """`cloud` of the stretch y (1, T), then CENTRED of the centred version."""
    centred = cloud(delay.distances(y, lag, dim, n_points, centred=True))
    return np.r_[cloud(delay.distances(y, lag, dim, n_points)), centred[[NAMES.index(c) for c in CENTRED]]]


def patient_readouts(conn: dict[str, np.ndarray], rng: np.random.Generator, dim: int = 7, n_points: int = 150,
                     n_segments: int = 20, n_surrogates: int = 2, min_segments: int = 12) -> dict[str, np.ndarray]:  # fmt: skip
    """e1_* from Stage 3's dl_x (S, C, T) and dl_half (S,). For each of NAMES: data minus surrogates
    (`e1_total`), the same per half (`_half`), without subtraction (`_raw`, `_raw_half`) and the
    surrogates themselves (`_surr`, `_surr_half`); for CENTRED data minus surrogates (`e1_total_centred`);
    e1_curve and e1_curve_surr (GRID); e1_image and e1_landscape_layers (data minus surrogates). NaN when a half
    has fewer than `min_segments` clean segments; {} when Stage 3 stored no segments."""
    if "dl_x" not in conn:
        return {}
    x, half = np.asarray(conn["dl_x"], dtype=float), np.asarray(conn["dl_half"])
    k, c = len(NAMES), x.shape[1]
    end = k + N_PICTURES
    v, s = np.full((2, 2, end + len(CENTRED)), np.nan)
    n, tau, used = [int((half == i).sum()) for i in range(2)], np.full((2, c), np.nan), [0, 0]
    if min(n) >= min_segments:
        for i in range(2):
            seg = delay.standardise(x[half == i])
            tau[i] = lag = [delay.embedding_delay(seg[:, [e]]) for e in range(c)]
            pick = np.unique(np.rint(np.linspace(0, n[i] - 1, min(n_segments, n[i]))).astype(int))
            used[i], data, surr = pick.size, [], []
            for w in seg[pick]:
                for e in range(c):
                    y = end_match(w[e], w.shape[1] // 5)[None]
                    data.append(clouds(y, lag[e], dim, n_points))
                    surr += [clouds(delay.surrogate(y, rng), lag[e], dim, n_points) for _ in range(n_surrogates)]
            v[i], s[i] = np.mean(data, axis=0), np.mean(surr, axis=0)
    at = k + GRID.size
    out = {"curve": v[:, k:at].mean(axis=0), "curve_surr": s[:, k:at].mean(axis=0), "delay_half": tau, "n_half": used}
    for m in ("image", "landscape_layers"):
        n_cells = int(np.prod(PICTURES[m]))
        out[m] = (v - s)[:, at : at + n_cells].mean(axis=0).reshape(PICTURES[m])
        at += n_cells
    for j, m in enumerate(NAMES):
        for tag, h in (("", v[:, j] - s[:, j]), ("_raw", v[:, j]), ("_surr", s[:, j])):
            out.update({m + tag: h.mean(), f"{m}{tag}_half": h})
    for j, m in enumerate(CENTRED, start=end):
        h = v[:, j] - s[:, j]
        out.update({f"{m}_centred": h.mean(), f"{m}_centred_half": h})
    return {f"e1_{a}": np.array(b) for a, b in out.items()}


def long_readouts(conn: dict[str, np.ndarray], rng: np.random.Generator, dim: int = 7, n_points: int = 150,
                  n_segments: int = 20, n_surrogates: int = 2) -> dict[str, np.ndarray]:  # fmt: skip
    """e1_longest_10s and its halves from Stage 3's dl_x10: the longest loop minus surrogates, with the steps above, and the share
    of electrodes at the longest delay (`_limit`). NaN when a half has fewer than LONG_MIN pieces."""
    if "dl_x10" not in conn:
        return {}
    x, half = np.asarray(conn["dl_x10"], dtype=float), np.asarray(conn["dl_half10"])
    v, limit, j = np.full(2, np.nan), [], NAMES.index("longest")
    if min((half == i).sum() for i in range(2)) >= LONG_MIN:
        for i in range(2):
            seg = delay.standardise(x[half == i])
            lag = [delay.embedding_delay(seg[:, [e]], longest=LONG_DELAY) for e in range(seg.shape[1])]
            limit += [t >= LONG_DELAY for t in lag]
            out = []
            for w in seg[np.unique(np.rint(np.linspace(0, len(seg) - 1, min(n_segments, len(seg)))).astype(int))]:
                for e, t in enumerate(lag):
                    y = end_match(w[e], w.shape[1] // 5)[None]
                    s = [cloud(delay.distances(delay.surrogate(y, rng), t, dim, n_points))[j] for _ in range(n_surrogates)]
                    out.append(cloud(delay.distances(y, t, dim, n_points))[j] - np.mean(s))
            v[i] = np.mean(out)
    return {"e1_longest_10s": np.array(v.mean()), "e1_longest_10s_half": v, "e1_longest_10s_limit": np.array(np.mean(limit) if limit else np.nan)}
