"""Milestone 1 patient network (2026-12-21): ONE debiased wPLI^2 from all used sub-epochs of a
fixed set of 60 s windows, and a balanced shared-sign block surrogate null.

Why. The per-window shared-sign surrogate (surrogate_null.py) flips one sign per 12-sub-epoch
block, about 4-5 blocks per window. A stationary lagged coupling keeps the share
f(s) = ((sum_k s_k)^2 - K) / (K (K - 1)) of its dwPLI^2 in a surrogate with signs s: on average
0.21, f = 1 (the surrogate IS the data) in 6 % of draws, and the null's 95th percentile of f is 1.0
(independent review 2026-12-18, checked by simulation). A real stable ring then hides in its own
null. Balancing the signs (exactly half of the blocks flipped) gives f = -1 / (K - 1), about 0,
in every draw. That only works when the estimate and the signs share the sum: here the numerator
is (sum over ALL blocks of the patient's windows of s_b B_b)^2, so the windows are pooled into one
estimate, not averaged after squaring.

Pooling also changes the estimand: a lag must be consistent over the whole set of windows (8
minutes), not only within one minute. Its null SD falls like 1 / K (K = 8 x 48 = 384 here) instead
of like 1 / (50 sqrt(8)) for the mean of eight window estimates.

Blocks: `block` consecutive USED sub-epochs (Stage 3 uses a sorted random choice of K clean ones,
so a block can span a dropped sub-epoch); the first floor(K / block) x block of each window are
used, so every block has the same size. Halves: the first and the second half of the windows in
time, each balanced on its own (so the halves' surrogates are balanced too, and the whole is).
A half with an odd number of blocks drops its last block from every estimate.

Validity: with no lagged coupling the sign of each I_k is symmetric and, block by block, independent
of the rest, so the data and any FIXED sign pattern have the same distribution; balanced patterns
are a valid Monte Carlo null. Global sign does not matter (the numerator is a square), so the first
block's sign is fixed at +1 and patterns are drawn without repeats where possible.
"""

from __future__ import annotations

from math import comb

import numpy as np


def im_cross(spec: np.ndarray) -> np.ndarray:
    """(K, E, F) imaginary cross-spectra of (K, C, F) sub-epoch spectra, upper-triangle pairs."""
    c = spec.shape[1]
    iu = np.triu_indices(c, k=1)
    return np.imag(spec[:, iu[0], :] * np.conj(spec[:, iu[1], :]))


def block_stats(spec: np.ndarray, block: int) -> dict[str, np.ndarray]:
    """Per-block sums over `block` consecutive used sub-epochs of one window: b1 = sum I,
    b2 = sum I^2, ba = sum |I|, each (n_blocks, E, F); n_blocks = K // block."""
    im = im_cross(spec)
    nb = im.shape[0] // int(block)
    if nb < 1:
        raise ValueError(f"window has {im.shape[0]} sub-epochs, fewer than one block of {block}")
    x = im[: nb * block].reshape(nb, block, *im.shape[1:])
    return {"b1": x.sum(axis=1), "b2": (x**2).sum(axis=1), "ba": np.abs(x).sum(axis=1)}


def estimate(b1: np.ndarray, b2: np.ndarray, ba: np.ndarray, signs: np.ndarray | None = None,
             bins: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
    """(E,) or (n, E) pooled debiased wPLI^2 from block sums (nb, E, F), averaged over `bins`.
    signs: None (the data), (nb,) or (n, nb)."""
    s2, sa = b2.sum(axis=0), ba.sum(axis=0)
    den = sa**2 - s2
    if bins is not None:
        b1, s2, den = b1[..., bins], s2[..., bins], den[..., bins]
    s1 = b1.sum(axis=0) if signs is None else np.tensordot(np.atleast_2d(signs), b1, axes=(1, 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        est = np.where(den > 0, (s1**2 - s2) / den, 0.0)
    out = est.mean(axis=-1)
    return out if signs is None or np.ndim(signs) == 2 else out[0]


def balanced_signs(nb: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, nb) sign patterns with exactly nb / 2 minus signs and the first sign +1; distinct while
    the n_patterns = C(nb - 1, nb / 2) allow it, then repeated in random order."""
    if nb % 2 or nb < 2:
        raise ValueError(f"balanced signs need an even number of blocks, got {nb}")
    total = comb(nb - 1, nb // 2)
    out, seen = [], set()
    while len(out) < n:
        neg = 1 + rng.choice(nb - 1, size=nb // 2, replace=False)
        key = tuple(sorted(neg.tolist()))
        if key in seen and len(seen) < total:
            continue
        seen.add(key)
        s = np.ones(nb)
        s[neg] = -1.0
        out.append(s)
    return np.asarray(out)


def _even(stats: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    cat = {k: np.concatenate([s[k] for s in stats]) for k in ("b1", "b2", "ba")}
    nb = cat["b1"].shape[0] // 2 * 2
    return {k: v[:nb] for k, v in cat.items()}


def patient_network(stats: list[dict[str, np.ndarray]], n_surrogates: int, rng: np.random.Generator,
                    bin_sets: dict[str, np.ndarray | None]) -> dict[str, np.ndarray]:  # fmt: skip
    """For each named bin set: z (E,), surrogates (n, E), halves (2, E) and half surrogates
    (2, n, E). `stats` are the windows' block_stats in time order."""
    h = (len(stats) + 1) // 2
    parts = [_even(stats[:h]), _even(stats[h:])]
    whole = {k: np.concatenate([p[k] for p in parts]) for k in ("b1", "b2", "ba")}
    sig = [balanced_signs(p["b1"].shape[0], n_surrogates, rng) for p in parts]
    sig_all = np.concatenate(sig, axis=1)
    out: dict[str, np.ndarray] = {}
    for name, bins in bin_sets.items():
        out[f"{name}_z"] = estimate(**whole, bins=bins)
        out[f"{name}_surrogates"] = estimate(**whole, signs=sig_all, bins=bins)
        out[f"{name}_halves"] = np.stack([estimate(**p, bins=bins) for p in parts])
        out[f"{name}_half_surrogates"] = np.stack(
            [estimate(**p, signs=s, bins=bins) for p, s in zip(parts, sig)])  # fmt: skip
    out["n_blocks"] = np.array([p["b1"].shape[0] for p in parts])
    return out


def choose_windows(table, band: str, n: int) -> tuple[np.ndarray, dict[str, float]]:
    """Positions (in `table`) of the n windows for the patient network, and facts about them.

    The n consecutive usable primary-scale windows with the shortest time span inside ONE recording
    (the earliest such run on ties), on the earliest day that has a recording with n of them. Close
    together because pooling assumes that the direction of the lag is stable, and because the span
    of randomly spread windows grows with recording length, which may depend on outcome. Fallbacks:
    the first n usable windows of the earliest day with enough over several recordings, then the
    first n over all days (mixed_days = 1). Fewer than n in all: an empty array.
    span_min is NaN when the windows come from several recordings (gaps between files unknown)."""
    t = table.reset_index(drop=True)
    prim = (t["scale"] == "primary").to_numpy()
    start, stop = t["start_s"].to_numpy(dtype=float), t["stop_s"].to_numpy(dtype=float)
    ok = prim & t[f"usable_{band}"].to_numpy(dtype=bool)
    day = t["days_from_arrest"].to_numpy(dtype=float) if "days_from_arrest" in t else np.zeros(len(t))
    rec = t["recording_id"].astype(str).to_numpy()
    fo = t["file_order"].to_numpy(dtype=float) if "file_order" in t else np.zeros(len(t))
    pos = np.flatnonzero(ok)
    pos = pos[np.lexsort((start[pos], fo[pos], day[pos]))]
    info = {"mixed_days": 0.0, "n_recordings": 0.0, "span_min": float("nan"),
            "recorded_min": float((stop - start)[prim].sum() / 60.0),
            "usable_min": float((stop - start)[ok].sum() / 60.0)}  # fmt: skip
    if pos.size < n:
        return np.array([], dtype=int), info
    for d in np.unique(day[pos]):
        best: tuple[float, np.ndarray] | None = None
        for r in dict.fromkeys(rec[pos[day[pos] == d]]):
            q = pos[(day[pos] == d) & (rec[pos] == r)]
            if q.size >= n:
                span = stop[q[n - 1:]] - start[q[: q.size - n + 1]]
                i = int(np.argmin(np.round(span, 6)))
                if best is None or span[i] < best[0] - 1e-6:
                    best = (float(span[i]), q[i:i + n])
        if best is not None:
            return best[1], {**info, "n_recordings": 1.0, "span_min": best[0] / 60.0}
    days = [d for d in np.unique(day[pos]) if (day[pos] == d).sum() >= n]
    pick = pos[day[pos] == days[0]][:n] if days else pos[:n]
    return pick, {**info, "n_recordings": float(len(set(rec[pick]))), "mixed_days": float(not days)}


def cross_blocks(spec: np.ndarray, block: int) -> np.ndarray:
    """(nb, F, C, C) complex cross-spectra summed over the same blocks as `block_stats`."""
    k, c, f = spec.shape
    nb = k // int(block)
    x = spec[: nb * block].transpose(2, 0, 1).reshape(f, nb, block, c)
    return np.einsum("fbkc,fbkd->bfcd", x, np.conj(x)).astype(np.complex64)


def pair_count(blocks: np.ndarray, rng: np.random.Generator, n_surrogates: int = 99) -> float:
    """Number of independent lagged source pairs above noise, from `cross_blocks` output.

    Band mean of the power-normalised cross-spectrum, whitened with its real part (18 dimensions:
    the average reference removes one); each independent lagged pair adds one pair of equal singular
    values to the antisymmetric imaginary part. Counted when above the 95th percentile of the
    LARGEST singular value under balanced block sign flips. Blind to volume conduction. In
    simulation the count was right in 97 % of 8 min recordings; a star, a rotating wave and a
    4-ring with equal links count as one pair."""
    b = np.asarray(blocks, dtype=complex)
    b = b[: len(b) // 2 * 2]
    s = b.sum(axis=0)
    tr = np.real(np.einsum("fcc->f", s))
    if not (tr > 0).all() or len(b) < 4:
        return float("nan")
    b = (b / tr[None, :, None, None]).mean(axis=1)  # (nb, C, C)
    w, v = np.linalg.eigh(np.real(b.sum(axis=0)))
    keep = w > 1e-6 * w[-1]
    keep[0] = False
    v = v[:, keep] / np.sqrt(w[keep])
    im = np.einsum("ca,bcd,de->bae", v, np.imag(b), v)
    im = (im - im.transpose(0, 2, 1)) / 2
    obs = np.linalg.svd(im.sum(axis=0), compute_uv=False)[::2]
    null = np.linalg.svd(np.tensordot(balanced_signs(len(b), n_surrogates, rng), im, axes=(1, 0)),
                         compute_uv=False)[:, 0]  # fmt: skip
    k = max(1, int(0.05 * (n_surrogates + 1)))
    return float((obs > np.sort(null)[-k]).sum())


def signed_coupling(stats: list[dict[str, np.ndarray]], power: list[np.ndarray]) -> np.ndarray:
    """(E,) signed lagged coupling: the imaginary part of coherency of all used sub-epochs
    (`power`: per window, their summed power (C, F)), mean over bins. Unlike dwPLI^2 it keeps which electrode leads, and it is linear in the source mixing."""
    p = np.sum(power, axis=0)
    i, j = np.triu_indices(p.shape[0], k=1)
    im = np.sum([s["b1"].sum(axis=0) for s in stats], axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = im / np.sqrt(p[i] * p[j])
    return np.nan_to_num(x).mean(axis=1)


def pair_dominance(signed: np.ndarray) -> float:
    """Share (0-1) of the signed coupling that ONE lagged source pair can explain: energy of the
    leading rank-2 part of the antisymmetric matrix. Noise when nothing is coupled: read it with pair_count. One pair or a star gives 1 whatever the volume
    conduction; so does a rotating wave, so it is a comparator, not a test for rings."""
    n = int(round((1 + np.sqrt(1 + 8 * signed.size)) / 2))
    a = np.zeros((n, n))
    a[np.triu_indices(n, k=1)] = signed
    s2 = np.linalg.svd(a - a.T, compute_uv=False) ** 2
    return float(s2[:2].sum() / s2.sum()) if s2.sum() > 0 else float("nan")
