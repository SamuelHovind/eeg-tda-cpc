"""Stage 7, descriptive: mean excess Betti-1 curve of every candidate over the pilot patients.

The excess curve is the patient's Betti-1 curve on the rank filtration minus the null's mean curve
(Stage 4 `cand_{tag}_{null}_{agg}_excess`, one value per point of the landscape grid). Its mean over
patients says at which edge densities the data have more (above 0) or fewer (below 0) loops than
the null; the area under it is the `auc` readout. Reported per candidate as mean, SE and n per grid
point, so the plot can draw a 95 % band (mean +- 1.96 SE). The reference "what coupling-free data
give" is the same curve with the patient's surrogates in place of the data, in
null_calibration.json (`excess_curve`, own nulls only).

Output: results/pilot/excess_curves.json (aggregates; a curve resting on fewer than 5 patients is
masked by the export).
"""

from __future__ import annotations

import numpy as np

from eegtda.config import Config
from eegtda.pilot.common import PatientInputs
from eegtda.topology import stage as stage4
from eegtda.topology.candidates import AGGREGATIONS, CANDIDATE_RANKINGS, NULLS


def curve_summary(curves: list[np.ndarray]) -> dict:
    """{'mean', 'se', 'n'} over the rows that are finite everywhere (n = rows used)."""
    x = np.array([c for c in curves if np.isfinite(c).all()], dtype=float)
    if x.size == 0:
        return {"mean": None, "se": None, "n": 0}
    n = x.shape[0]
    se = x.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.full(x.shape[1], np.nan)
    return {"mean": x.mean(axis=0).tolist(), "se": se.tolist(), "n": int(n)}


def excess_curves(cfg: Config, inputs: list[PatientInputs]) -> dict:
    grid = stage4.settings(cfg)["grid"]
    out: dict = {"grid": np.asarray(grid, dtype=float).tolist(), "n_patients": len(inputs)}
    curves: dict = {}
    for tag in CANDIDATE_RANKINGS:
        for null in NULLS:
            for agg in AGGREGATIONS:
                key = f"cand_{tag}_{null}_{agg}_excess"
                rows = [
                    np.asarray(p.topology[key], dtype=float) for p in inputs if key in p.topology
                ]
                curves[f"{tag}_{null}_{agg}"] = curve_summary(rows)
    out["candidates"] = curves
    return out
