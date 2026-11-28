"""Stage 7 tests on whether there is something to measure (outcome-blind, aggregates only).

background_rule_check  (decision background_channel_rule). Per window, the median-channel RMS
    amplitude is set against the class each channel rule gives. A rule that suits the data calls
    the windows at suppression amplitude (< 2.5 uV RMS, about 10 uV peak to peak) suppressed or
    burst-suppressed, and leaves the clearly active windows (>= 10 uV RMS) continuous. Reported
    per window (the rule works on windows) and per patient (most frequent class).

signal_above_noise  (tests 1-2). Stage 3's share of edges above the window's surrogate 95th
    percentile is 5 % when there is no lagged coupling. Per patient the mean over the windows
    Stage 4 would use, by amplitude band and by background class: the share of patients with
    clearly more than the nominal 5 % (> 7.5 %, the upper end of Bradley's liberal band, and
    > 10 %) is the share with measurable coupling; the rest are "low-coupling exposure".

signal_vs_surrogates  (tests 1-2, chance reference). "x % of patients above 7.5 %" means little
    without the share expected with no coupling. On the windows Stage 4 selected, per window the
    share of data edges above the surrogates' 95th percentile (upper) and below their 5th
    (lower). Coupling raises dwPLI^2, so it moves edges into the upper tail and never into the
    lower one; without coupling the two tails behave alike, including the extra spread that
    comes from edges sharing noise within a window. Per patient d = mean(upper - lower); a
    patient counts as coupled if d > margin (0.025: 7.5 % against 5 %), and the no-coupling
    reference is the mirror share with -d > margin. Excess = coupled share - mirror share.
    (A reference from surrogates against surrogates is also reported, but it understates the
    chance spread: sign-flip surrogate edges are independent across pairs, data edges are not.
    On 4 npz patients it gave 75 % vs 0 % where the pooled rate was a null-like 5.8 %.)

geometry  (test 4, decision residual_terms). On each patient-mean edge vector: the share of the
    variance left after the electrode-level fit that distance-quartile terms explain, against its
    chance level 3 / (E - n) = 0.020, and the Spearman correlation of coupling with scalp distance.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.pilot.common import PatientInputs, quantiles, rate
from eegtda.schemas import BACKGROUND_CLASSES
from eegtda.topology.graph_topology import SCALP_XY, residual
from eegtda.windows.background import CHANNEL_RULES

AMP_BANDS = ((0.0, 2.5), (2.5, 5.0), (5.0, 10.0), (10.0, math.inf))  # uV RMS, median channel
NOMINAL = 0.05


def amp_band(a: float) -> str:
    for lo, hi in AMP_BANDS:
        if lo <= a < hi:
            return f"{lo:g}-{hi:g} uV" if hi < math.inf else f">= {lo:g} uV"
    return "unknown"


def primary_windows(cfg: Config, patient_ids: list[str]) -> list[pd.DataFrame]:
    """Stage 2/3 primary-scale window tables (usable in the primary band) of the given patients."""
    paths = Paths.from_config(cfg)
    band = str(cfg.decisions.get("band"))
    out = []
    for pid in patient_ids:
        f = paths.windows(pid)
        if not f.exists():
            continue
        t = pd.read_parquet(f)
        t = t[(t["scale"] == "primary") & t[f"usable_{band}"].astype(bool)]
        if len(t):
            out.append(t)
    return out


def _dominant(classes: pd.Series) -> str:
    n = classes.value_counts()
    return max(BACKGROUND_CLASSES, key=lambda c: (int(n.get(c, 0)), -BACKGROUND_CLASSES.index(c)))


def background_rule_check(tables: list[pd.DataFrame]) -> dict:
    if not tables or "amplitude_rms_uv" not in tables[0]:
        return {"n_patients": len(tables), "available": False}
    allw = pd.concat(tables, ignore_index=True)
    allw["amp_band"] = allw["amplitude_rms_uv"].map(amp_band)
    out: dict = {"n_patients": len(tables), "n_windows": len(allw), "available": True, "rules": {}}
    for rule in CHANNEL_RULES:
        col = f"background_class_{rule}"
        low = allw[allw["amplitude_rms_uv"] < AMP_BANDS[0][1]]
        high = allw[allw["amplitude_rms_uv"] >= AMP_BANDS[-1][0]]
        per_band = {
            b: {c: int((g[col] == c).sum()) for c in BACKGROUND_CLASSES}
            for b, g in allw.groupby("amp_band")
        }
        pat = pd.DataFrame(
            {"amp": [float(t["amplitude_rms_uv"].median()) for t in tables],
             "cls": [_dominant(t[col]) for t in tables]}
        )  # fmt: skip
        pat["amp_band"] = pat["amp"].map(amp_band)
        out["rules"][rule] = {
            "low_amplitude_windows_called_suppressed": rate(
                low[col].isin(["suppressed", "burst_suppression"])
            ),
            "active_windows_called_continuous": rate(high[col] == "continuous"),
            "windows_by_amplitude_band": per_band,
            "patients_by_amplitude_band": {
                b: {c: int((g["cls"] == c).sum()) for c in BACKGROUND_CLASSES}
                for b, g in pat.groupby("amp_band")
            },
        }
    return out


def signal_above_noise(tables: list[pd.DataFrame], rule: str) -> dict:
    if not tables or "frac_edges_above_null" not in tables[0]:
        return {"n_patients": len(tables), "available": False}
    col = (
        f"background_class_{rule}"
        if f"background_class_{rule}" in tables[0]
        else "background_class"
    )
    pat = pd.DataFrame(
        {
            "frac": [float(t["frac_edges_above_null"].mean()) for t in tables],
            "amp": [
                float(t["amplitude_rms_uv"].median()) if "amplitude_rms_uv" in t else np.nan
                for t in tables
            ],
            "cls": [_dominant(t[col]) for t in tables],
        }
    )
    pat["amp_band"] = pat["amp"].map(amp_band)
    windows = np.concatenate([t["frac_edges_above_null"].to_numpy(float) for t in tables])

    def summary(g: pd.DataFrame) -> dict:
        return {
            "n_patients": len(g),
            "patient_mean_frac": quantiles(g["frac"].to_numpy()),
            "share_above_7.5pct": rate(g["frac"] > 0.075),
            "share_above_10pct": rate(g["frac"] > 0.10),
        }

    return {
        "available": True,
        "nominal": NOMINAL,
        "background_rule": rule,
        "windows": {
            "n": int(windows.size),
            "frac_edges_above_null": quantiles(windows),
            "pooled": float(np.nanmean(windows)),
        },  # fmt: skip
        "all_patients": summary(pat),
        "by_amplitude_band": {b: summary(g) for b, g in pat.groupby("amp_band")},
        "by_background_class": {c: summary(g) for c, g in pat.groupby("cls")},
    }


def signal_vs_surrogates(inputs, margin: float = 0.025) -> dict:  # noqa: ANN001
    diff, upper_w, lower_w, surr_means = [], [], [], []
    for inp in inputs:
        s = inp.surrogates
        if s is None or s.ndim != 3 or s.shape[1] < 2 or not np.isfinite(s).all():
            continue
        w, n_s, _ = s.shape
        pooled = s.reshape(w, -1)
        hi, lo = np.quantile(pooled, 0.95, axis=1), np.quantile(pooled, 0.05, axis=1)
        up = (inp.z > hi[:, None]).mean(axis=1)
        dn = (inp.z < lo[:, None]).mean(axis=1)
        upper_w.append(up)
        lower_w.append(dn)
        diff.append(float(np.mean(up - dn)))
        for j in range(n_s):  # secondary reference: each surrogate against the others
            others = np.delete(s, j, axis=1).reshape(w, -1)
            surr_means.append(float((s[:, j] > np.quantile(others, 0.95, axis=1)[:, None]).mean()))
    d = np.array(diff)
    if not d.size:
        return {"available": False, "n_patients": 0}
    coupled, mirror = rate(d > margin), rate(-d > margin)
    return {
        "available": True,
        "n_patients": int(d.size),
        "margin": margin,
        "upper_minus_lower": quantiles(d),
        "pooled_upper": float(np.concatenate(upper_w).mean()),
        "pooled_lower": float(np.concatenate(lower_w).mean()),
        "share_coupled": coupled,
        "share_mirror": mirror,
        "excess_share": float(coupled["rate"] - mirror["rate"]),
        "surrogate_reference": {"share_above_7.5pct": rate(np.array(surr_means) > 0.05 + margin),
                                "note": "understates chance spread (independent surrogate edges)"},
    }  # fmt: skip


def geometry(inputs) -> dict:  # noqa: ANN001 (iterable of PatientInputs)
    iu = np.triu_indices(19, 1)
    dist = np.linalg.norm(SCALP_XY[iu[0]] - SCALP_XY[iu[1]], axis=1)
    r2, rho = [], []
    for inp in inputs:
        assert isinstance(inp, PatientInputs)
        z = inp.z.mean(axis=0)
        if z.size != dist.size or not np.isfinite(z).all():
            continue
        node = residual(z, distance=False)
        both = residual(z, distance=True)
        ss = float(np.sum(node**2))
        r2.append(1.0 - float(np.sum(both**2)) / ss if ss > 0 else np.nan)
        rz, rd = np.argsort(np.argsort(z)), np.argsort(np.argsort(dist))
        rho.append(float(np.corrcoef(rz, rd)[0, 1]))
    r2_a, rho_a = np.array(r2), np.array(rho)
    chance = 3.0 / (dist.size - 19)
    return {
        "n_patients": int(r2_a.size),
        "distance_r2_beyond_electrodes": quantiles(r2_a),
        "chance": chance,
        "share_above_2x_chance": rate(r2_a > 2 * chance) if r2_a.size else rate(np.array([], bool)),
        "spearman_coupling_vs_distance": quantiles(rho_a),
    }
