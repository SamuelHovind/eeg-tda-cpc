"""Pilot gate for decision `edge_ranking` (outcome-blind): does electrode strength drive the
raw-ranking Betti-1 excess?

Reads the Stage 7 files of the given patients (primary band) and reports, across patients:
  * node_r2: share of edge variance explained by one level per electrode, against its chance
    level (n - 1) / (E - 1) = 0.106 for 19 electrodes. Near chance: electrode strength is even
    and the two rankings should agree. Well above: the raw ranking is at risk.
  * Spearman correlation of node_sd (spread of the electrode levels) with the excess area under
    each ranking. A strong negative correlation under the raw ranking, and none under
    node_residual, is the bias the node_residual ranking removes.
  * Correlation between the two rankings' excess areas, and their means.

No outcome is read. Output: results/pilot/electrode_strength.json (aggregates only; no IDs).
Run:  python -m eegtda.pilot.electrode_strength --config configs/local.yaml [--subset pilot]
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from eegtda.cohort.split import load_patient_ids
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.topology.graph_topology import RANKING_TAG, node_r2_chance
from eegtda.utils.outcome_guard import outcome_blind


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x[ok])).astype(float)
    ry = np.argsort(np.argsort(y[ok])).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _quantiles(v: np.ndarray) -> dict[str, float]:
    v = v[np.isfinite(v)]
    if not v.size:
        return {"median": float("nan"), "q25": float("nan"), "q75": float("nan")}
    q25, med, q75 = np.quantile(v, [0.25, 0.5, 0.75])
    return {"median": float(med), "q25": float(q25), "q75": float(q75)}


def electrode_strength_report(cfg: Config, patient_ids: list[str]) -> dict:
    paths = Paths.from_config(cfg)
    rows: dict[str, list[float]] = {"node_r2": [], "node_sd": [], "auc_raw": [], "auc_noderes": []}
    n_missing = 0
    ranking = None
    with outcome_blind():
        for pid in patient_ids:
            f = paths.topology(pid)
            if not f.exists():
                n_missing += 1
                continue
            with np.load(f) as t:
                chosen = str(t["edge_ranking"]) if "edge_ranking" in t.files else "raw"
                if ranking is None:
                    ranking = chosen
                elif chosen != ranking:
                    raise ValueError(
                        "Stage 7 files were made with different edge_ranking values; rerun Stage 7"
                    )
                other = "node_residual" if chosen == "raw" else "raw"
                tag = RANKING_TAG[other]
                if f"scalar_auc_excess_h1_{tag}" not in t.files or "scalar_node_r2" not in t.files:
                    raise ValueError(
                        "Stage 7 files predate the edge-ranking readouts; rerun Stage 7"
                    )
                primary = float(t["scalar_auc_excess_h1"])
                alt = float(t[f"scalar_auc_excess_h1_{tag}"])
                rows["node_r2"].append(float(t["scalar_node_r2"]))
                rows["node_sd"].append(float(t["scalar_node_sd"]))
                rows["auc_raw"].append(primary if chosen == "raw" else alt)
                rows["auc_noderes"].append(alt if chosen == "raw" else primary)
    v = {k: np.asarray(x, dtype=float) for k, x in rows.items()}
    return {
        "n_patients": int(v["node_r2"].size),
        "n_without_topology": n_missing,
        "edge_ranking_in_stage7": ranking,
        "node_r2": _quantiles(v["node_r2"]),
        "node_r2_chance": node_r2_chance(19),
        "share_node_r2_above_2x_chance": float(np.mean(v["node_r2"] > 2 * node_r2_chance(19)))
        if v["node_r2"].size
        else float("nan"),
        "node_sd": _quantiles(v["node_sd"]),
        "auc_excess_h1_raw": _quantiles(v["auc_raw"]),
        "auc_excess_h1_node_residual": _quantiles(v["auc_noderes"]),
        "spearman_node_sd_vs_auc_raw": _spearman(v["node_sd"], v["auc_raw"]),
        "spearman_node_sd_vs_auc_node_residual": _spearman(v["node_sd"], v["auc_noderes"]),
        "spearman_auc_raw_vs_node_residual": _spearman(v["auc_raw"], v["auc_noderes"]),
    }


def run(cfg: Config, subset: str = "pilot") -> dict:
    report = electrode_strength_report(cfg, load_patient_ids(cfg, subset))  # type: ignore[arg-type]
    out = Paths.from_config(cfg).pilot_dir / "electrode_strength.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"subset": subset, **report}, indent=1), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--subset", default="pilot", choices=["pilot", "discovery", "all"])
    p.add_argument("--allow-proposed", action="store_true")
    a = p.parse_args(argv)
    report = run(Config.load(a.config, allow_proposed=a.allow_proposed), a.subset)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
