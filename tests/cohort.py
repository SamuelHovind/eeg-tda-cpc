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
    judged = [m.MEASURES[k] for v in m.JUDGED.values() for k in v]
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
        p["m1_ta_curve"], p["m1_ta_vec"] = rng.normal(size=N_EDGES), rng.normal(size=5)
        p["e1_vec"], p["e1_vec_surr"] = rng.normal(size=60), rng.normal(size=60)
        ps.append(p)
    return ps, pd.Series(cpc.astype(float), index=[p["id"] for p in ps])


def use(monkeypatch, ps, cpc):
    """Let the CPC test read these patients instead of files."""
    from eegtda import cpc_test
    from eegtda.cohort import metadata

    ids = [p["id"] for p in ps]
    sex = {k: i % 2 for i, k in enumerate(ids)}
    monkeypatch.setattr(metadata, "eligible_ids", lambda cfg: ids)
    monkeypatch.setattr(metadata, "load_outcomes", lambda cfg: pd.DataFrame({"patient_id": ids, "cpc": cpc.to_numpy()}))
    monkeypatch.setattr(cpc_test, "load", lambda cfg, ids: ps)
    monkeypatch.setattr(cpc_test, "covariates", lambda cfg, who: (
        np.array([[sex[k]] for k in who], float), np.array([sex[k] for k in who])))
