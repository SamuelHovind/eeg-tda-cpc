"""Made-up patients as Stages 3 and 4 would save them, with known relations. Not EEG."""

import numpy as np
import pandas as pd

from eegtda import milestone1 as m
from eegtda.topology.graph_topology import N_EDGES


def cohort(n=260, seed=0, own=0.0, by_severity=0.0, noise=0.4):
    """Severity and the ordinary measures share four factors. Every loop measure follows the factors;
    the judged ones also get `own`, information that no ordinary measure has and that follows CPC with
    strength `by_severity`. Returns (patients, CPC)."""
    rng = np.random.default_rng(seed)
    f, mine = rng.normal(size=(n, 4)), rng.normal(size=n)
    load = {k: rng.normal(size=(4, d)) for k, d in (("sig", 14), ("sp", 20), ("net", 1))}
    severity = f @ [0.8, 0.5, 0, 0] + by_severity * mine + rng.logistic(size=n)
    cpc = np.array([1, 2, 3, 4, 5])[np.digitize(severity, np.quantile(severity, [0.2, 0.4, 0.52, 0.7]))]
    judged = [m.MEASURES[k] for v in m.COMPARED.values() for k in v]
    ps = []
    for i in range(n):
        p = {"id": f"patient-{i:03d}", "pn_recorded_min": 20.0, "pn_n_recordings": 1.0, "pn_usable_min": 15.0}
        two = lambda v, s: np.asarray(v) + s * rng.normal(size=(2, *np.shape(v)))  # noqa: E731, B023
        for key, name in (("pn_signal", "sig"), ("dl_spatial", "sp")):
            h = two(f[i] @ load[name], noise)
            p[key], p[f"{key}_halves"] = h.mean(0), h
        level = 0.02 * np.exp(0.3 * f[i, 1])
        for b in ("ta", "theta", "alpha", "delta"):
            h = level * (1 + 0.5 * rng.normal(size=N_EDGES)) + 0.002 * rng.normal(size=(2, N_EDGES))
            p[f"pn_{b}_z"], p[f"pn_{b}_halves"] = h.mean(0), h
            p[f"pn_{b}_surrogates"] = 0.002 * rng.normal(size=(40, N_EDGES))
        p["pn_ta_signed"], p["pn_ta_signed_halves"] = rng.normal(size=N_EDGES), rng.normal(size=(2, N_EDGES))
        for k, v in (("pn_pair_count", 1.0), ("pn_suppression", 0.6 if i % 13 == 0 else 0.02 * abs(f[i, 0])), ("pn_span_min", 8.0),
                     ("pn_day", float(1 + i % 2))):  # fmt: skip
            p[k], p[f"{k}_halves"] = v, np.full(2, v)
        for k in m.MEASURES.values():
            base = f[i] @ [0.5, 0.5, 0.5, 0.5]
            h = two(np.sqrt(1 - own) * base + np.sqrt(own) * mine[i] if k in judged else base, 0.5)
            p[k], p[f"{k}_half"] = h.mean(), h
        p["m1_ta_loop_nodes"], p["m1_ta_loop4_surr"] = float(4 + i % 3), 0.5
        for k in ("m1_ta_longest_avg", "m1_ta_longest5_avg"):
            p[f"{k}_p_upper"], p[f"{k}_p_lower"] = (0.01, 1.0) if i % 2 else (0.5, 0.5)
        p["m1_ta_curve"] = rng.normal(size=N_EDGES)
        p["e1_curve"], p["e1_curve_surr"] = rng.normal(size=40), rng.normal(size=40)
        p["m1_ta_image"], p["e1_image"] = rng.normal(size=(19, 19)), rng.normal(size=(30, 30))
        p["m1_ta_landscape_layers"], p["e1_landscape_layers"] = rng.normal(size=(5, 57)), rng.normal(size=(5, 61))
        ps.append(p)
    return ps, pd.Series(cpc.astype(float), index=[p["id"] for p in ps])


def use(cfg, ps, cpc, sex=None):
    """Write these patients as Stages 0, 3 and 4 leave them, each table in another order."""
    from eegtda.paths import Paths
    from eegtda.pipeline import _mark
    from eegtda.utils.files import save_npz

    paths, ids, rng = Paths.from_config(cfg), [p["id"] for p in ps], np.random.default_rng(0)
    sex = sex or {k: "male" if i % 2 else "female" for i, k in enumerate(ids)}
    mix = lambda: [ids[i] for i in rng.permutation(len(ids))]  # noqa: E731
    paths.cohort_dir.mkdir(parents=True, exist_ok=True)
    a, b, c = mix(), mix(), mix()
    pd.DataFrame({"patient_id": a, "sex": [sex[k] for k in a], "eligible": True}).to_parquet(paths.patients_table)
    pd.DataFrame({"patient_id": b, "cpc": [float(cpc[k]) for k in b]}).to_parquet(paths.outcomes_table)
    pd.DataFrame({"patient_id": c, "recording_id": [f"rec-{k}" for k in c], "file_order": 0, "analysed": True, "layout_id": "L",
                  "in_analysis_days": True, "eeg_complete": True, "duplicate_of": "", "gap_from_previous_s": np.nan, "possible_duplicate": False}
                 ).to_parquet(paths.recordings_table)  # fmt: skip
    for p in ps:
        save_npz(paths.connectivity(p["id"]), {k: np.asarray(v) for k, v in p.items() if k.startswith(("pn_", "dl_spatial"))})
        save_npz(paths.topology(p["id"]), {k: np.asarray(v) for k, v in p.items() if k.startswith(("m1_", "e1_", "dl_")) and "spatial" not in k})
        for s in (1, 2, 3, 4):
            _mark(cfg, s, p["id"])
