"""Stage 7 -> proposed locks: apply the pre-registered rules (configs/pilot_rules.yaml) to the pilot
report. Outcome-blind; proposes, never locks.

Writes results/pilot/proposed_locks.yaml (one entry per decision: value, basis, rationale, and the
`eegtda decisions lock` command) and results/pilot/decide_trace.json (every candidate with the gate
it passed or failed). Both carry the SHA-256 of the rules file and of the pilot report.

Verdict
  RED    no lagged coupling to measure (signal gate), or nothing reliable even after the one
         amendment: report Aim 1 (measurement) only; no topology outcome test.
  AMBER  coupling is measurable but no candidate passes reliability/uniqueness: apply the one
         pre-registered amendment (rules `amendment`) and rerun Stages 4-7, once.
  GREEN  at least one candidate passes every gate: its settings are proposed.

Gate order (rules file explains why): ranking (electrode, geometry) -> calibration -> reliability
-> uniqueness -> loops and sensitivity (bars only) -> preference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import yaml

from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.topology.candidates import (
    AGGREGATIONS,
    CANDIDATE_RANKINGS,
    DECISION_TO_KEY,
    NULLS,
    READOUTS,
)

# candidate tag -> decisions edge_ranking / residual_terms
TAG_DECISIONS = {
    "raw": ("raw", None),
    "noderes": ("node_residual", "node"),
    "noderes_dist": ("node_residual", "node_distance"),
    "residperm": ("residual_perm", "node"),
    "residperm_dist": ("residual_perm", "node_distance"),
}
KEY_TO_DECISION = {name: {v: k for k, v in m.items()} for name, m in DECISION_TO_KEY.items()}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _num(x: Any) -> float:
    return (
        float(x)
        if isinstance(x, (int, float)) and x is not None and math.isfinite(float(x))
        else math.nan
    )


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k), X ~ Binomial(n, p)."""
    from scipy.stats import binom

    return float(binom.sf(k - 1, n, p)) if n > 0 else math.nan


# ---- the decisions that do not depend on the candidates ---------------------------------------
def decide_background(rep: dict, rules: dict, proposed: str) -> dict:
    r = rules["background"]
    b = rep.get("background_rule") or {}
    if not b.get("available"):
        return {
            "value": proposed,
            "basis": "insufficient",
            "rationale": "Stage 2 amplitude columns missing",
        }
    rules_ok = {}
    n_low = 0
    for name, v in b["rules"].items():
        low, act = (
            v["low_amplitude_windows_called_suppressed"],
            v["active_windows_called_continuous"],
        )
        n_low = max(n_low, int(low.get("n") or 0))
        rules_ok[name] = (_num(low.get("rate")), _num(act.get("rate")))
    if n_low < r["min_low_amplitude_windows"]:
        return {"value": proposed, "basis": "insufficient",
                "rationale": f"only {n_low} windows below 2.5 uV RMS (< {r['min_low_amplitude_windows']}): "
                             f"the rules cannot be told apart; proposed value kept"}  # fmt: skip
    passing = [
        n for n in r["preference"]
        if rules_ok.get(n, (math.nan, math.nan))[0] >= r["min_called_suppressed"]
        and rules_ok[n][1] >= r["min_active_called_continuous"]
    ]  # fmt: skip
    if passing:
        sens, spec = rules_ok[passing[0]]
        return {"value": passing[0], "basis": "evidence",
                "rationale": f"strictest rule calling >= {r['min_called_suppressed']:.0%} of the {n_low} "
                             f"low-amplitude windows suppressed ({sens:.0%}) and leaving >= "
                             f"{r['min_active_called_continuous']:.0%} of active windows continuous ({spec:.0%})"}  # fmt: skip
    best = max(rules_ok, key=lambda n: rules_ok[n][0] + rules_ok[n][1])
    return {"value": best, "basis": "evidence-weak",
            "rationale": f"no rule met both criteria; best sum of the two shares: {best} "
                         f"({rules_ok[best][0]:.0%} / {rules_ok[best][1]:.0%})"}  # fmt: skip


def ranking_gate(rep: dict, rules: dict) -> tuple[set[str], dict, dict]:
    """Allowed candidate tags, and the edge_ranking / residual_terms evidence."""
    es, geo = rep.get("electrode_strength") or {}, rep.get("geometry") or {}
    r_e, r_g = rules["electrode"], rules["geometry"]
    node_ratio = _num((es.get("node_r2") or {}).get("median")) / _num(es.get("node_r2_chance"))
    rho = abs(_num(es.get("spearman_node_sd_vs_auc_raw")))
    electrode = (node_ratio > r_e["node_r2_over_chance"]) or (rho > r_e["max_abs_spearman_raw"])
    geo_ratio = _num((geo.get("distance_r2_beyond_electrodes") or {}).get("q50")) / _num(
        geo.get("chance")
    )
    distance = math.isfinite(geo_ratio) and geo_ratio > r_g["r2_over_chance"]
    allowed = {t for t in CANDIDATE_RANKINGS if not (t == "raw" and electrode)}
    allowed = {t for t in allowed if t == "raw" or t.endswith("_dist") == distance}
    e_info = {"electrode_structure": bool(electrode), "node_r2_over_chance": node_ratio, "abs_rho_raw": rho,
              "rationale": (f"electrode fit {node_ratio:.1f} x chance, |rho(spread, raw excess)| = {rho:.2f}: "
                            + ("raw ranking excluded" if electrode else "raw ranking allowed"))}  # fmt: skip
    g_info = {"value": "node_distance" if distance else "node", "distance_r2_over_chance": geo_ratio,
              "basis": "evidence" if math.isfinite(geo_ratio) else "insufficient",
              "rationale": f"distance terms explain {geo_ratio:.1f} x their chance share beyond the electrode fit "
                           f"(threshold {r_g['r2_over_chance']})"}  # fmt: skip
    return allowed, e_info, g_info


def signal_gate(rep: dict, rules: dict) -> dict:
    s = rep.get("signal_vs_surrogates") or {}
    need = rules["signal"]
    if not s.get("available") or int(s.get("n_patients") or 0) < need["min_patients"]:
        return {"measurable": None, "rationale": f"signal gate not judged (needs surrogates and >= "
                                                 f"{need['min_patients']} patients)"}  # fmt: skip
    ex = _num(s.get("excess_share"))
    ok = ex >= need["min_excess_share"]
    c, m = s["share_coupled"]["rate"], s["share_mirror"]["rate"]
    return {"measurable": bool(ok), "excess": ex,
            "rationale": f"{c:.0%} of patients have >= {s['margin']:.1%} more edges in the upper than the lower "
                         f"surrogate tail, {m:.0%} the reverse: excess {ex:+.0%} (needs >= {need['min_excess_share']:.0%})"}  # fmt: skip


# ---- candidates ----------------------------------------------------------------------------------
def candidate_trace(rep: dict, rules: dict, allowed: set[str]) -> list[dict]:
    cal = (rep.get("null_calibration") or {}).get("own_null_with_surrogates_as_data", {})
    lower_tail = _num(
        ((rep.get("null_calibration") or {}).get("surrogate_lower_tail") or {}).get("pooled")
    )
    rel = (rep.get("reliability") or {}).get("candidates", {})
    red = (rep.get("redundancy") or {}).get("candidates", {})
    loops = (rep.get("loop_presence") or {}).get("candidates", {})
    planted = (rep.get("planted_loops") or {}).get("candidates", {})
    rc, rr = rules["calibration"], rules["reliability"]
    lo_band, hi_band = rc["false_positive_band"]
    out = []
    for tag in CANDIDATE_RANKINGS:
        for null in NULLS:
            for agg in AGGREGATIONS:
                for readout in READOUTS:
                    key = f"cand_{tag}_{null}_{agg}_{readout}"
                    t: dict = {"key": key, "tag": tag, "null": null, "agg": agg, "readout": readout}
                    out.append(t)
                    own = cal.get(f"{tag}_{agg}") or {}
                    fpr = _num((own.get("false_positive_rate") or {}).get("rate"))
                    own_ok = lo_band <= fpr <= hi_band
                    if readout == "auc":
                        bias = _num((own.get("auc_excess") or {}).get("mean"))
                        sd = _num(
                            (rel.get(f"cand_{tag}_own_{agg}_auc") or {}).get("between_patient_sd")
                        )
                        t["area_bias_in_between_sd"] = abs(bias) / sd if sd > 0 else math.nan
                        own_ok = (
                            own_ok
                            and t["area_bias_in_between_sd"] <= rc["max_area_bias_in_between_sd"]
                        )
                    t["own_null_calibrated"] = bool(own_ok)
                    t["false_positive_rate"] = fpr
                    gates = []
                    primary_null = rc.get("primary_null", "either")
                    if tag not in allowed:
                        gates.append("ranking")
                    elif primary_null == "surrogate":
                        # the shared-sign surrogate null is exact by construction: only the
                        # lower-tail sanity check applies; own-null candidates are not chosen
                        if null == "own":
                            gates.append("surrogate null preferred")
                        elif not lower_tail <= rc["surrogate_lower_tail_max"]:
                            gates.append("calibration")
                    elif primary_null == "own" and null == "surr":
                        gates.append("own null preferred")
                    elif null == "own" and not own_ok:
                        gates.append("calibration")
                    elif null == "surr" and primary_null == "either" and (
                        own_ok or not lower_tail <= rc["surrogate_lower_tail_max"]
                    ):
                        gates.append("calibration" if not own_ok else "own null preferred")
                    r = rel.get(key) or {}
                    t["reliability"] = _num(r.get("reliability"))
                    t["reliability_noise_adjusted"] = _num(r.get("reliability_noise_adjusted"))
                    if not gates and not (t["reliability"] >= rr["floor"]
                                          and t["reliability_noise_adjusted"] >= rr["floor_noise_adjusted"]):  # fmt: skip
                        gates.append("reliability")
                    t["unique_vs_all"] = _num((red.get(key) or {}).get("unique_vs_all"))
                    if (
                        not gates
                        and not t["unique_vs_all"] >= rules["redundancy"]["min_unique_vs_all"]
                    ):
                        gates.append("uniqueness")
                    if readout == "bars":
                        lp = ((loops.get(f"{tag}_{null}") or {}).get(agg) or {}).get(
                            "share_with_bar"
                        ) or {}
                        share, n = _num(lp.get("rate")), int(lp.get("n") or 0)
                        t["loop_share"], t["loop_ratio"] = (
                            share,
                            share / fpr if fpr > 0 else math.nan,
                        )
                        t["loop_p"] = (
                            binom_sf(int(round(share * n)), n, fpr) if n and fpr > 0 else math.nan
                        )
                        k = f"{rules['sensitivity']['at_strength_sd']:g}"
                        det = ((((planted.get(f"{tag}_{null}_{agg}") or {}).get("strengths_sd") or {}).get(k) or {})
                               .get("detection") or {})  # fmt: skip
                        t["planted_detection"] = _num(det.get("rate"))
                        if not gates and not (t["loop_ratio"] >= rules["loops"]["min_ratio_to_false_rate"]
                                              and t["loop_p"] < rules["loops"]["alpha"]):  # fmt: skip
                            gates.append("no loops")
                        if (
                            not gates
                            and not t["planted_detection"] >= rules["sensitivity"]["min_detection"]
                        ):
                            gates.append("sensitivity")
                    t["failed"] = gates[0] if gates else None
    return out


def matching_target(rep: dict, rules: dict) -> dict | None:
    """Proposal for decision matching_reliability_target: the pre-registered quantile of
    nu_edge_reliability among non-suppressed pilot patients (None if not available)."""
    q = float((rules.get("matching") or {}).get("quantile", 0.25))
    dist = ((rep.get("signal_quality") or {}).get("edge_reliability_non_suppressed")) or {}
    v = _num(dist.get(f"q{int(round(q * 100)):02d}"))
    if not (0.0 < v < 1.0):
        return None
    return {"value": round(v, 3), "basis": "evidence",
            "rationale": f"{q:.0%} quantile of edge-profile reliability among non-suppressed pilot "
                         f"patients (n = {dist.get('n')})"}  # fmt: skip


def choose(trace: list[dict], rules: dict) -> dict | None:
    passing = [t for t in trace if t["failed"] is None]
    for readout in rules["readout_preference"]:
        key = DECISION_TO_KEY["primary_readout"][readout]
        pool = [t for t in passing if t["readout"] == key]
        if pool:
            return max(pool, key=lambda t: (t["unique_vs_all"], t["reliability_noise_adjusted"]))
    return None


# ---- top level ---------------------------------------------------------------------------------
def decide(rep: dict, rules: dict, cfg: Config) -> dict:
    proposals: dict = {}
    proposals["background_channel_rule"] = decide_background(
        rep, rules, str(cfg.decisions.get("background_channel_rule"))
    )
    allowed, e_info, g_info = ranking_gate(rep, rules)
    sig = signal_gate(rep, rules)
    trace = candidate_trace(rep, rules, allowed)
    chosen = choose(trace, rules)
    proposals["residual_terms"] = {k: g_info[k] for k in ("value", "basis", "rationale")}
    if sig["measurable"] is False:
        verdict = "RED"
        reason = "no measurable lagged coupling: " + sig["rationale"]
    elif chosen is None:
        amended = cfg.decisions.get("analysis_minutes") == rules["amendment"]["analysis_minutes"]
        verdict = "RED" if amended else "AMBER"
        counts: dict[str, int] = {}
        for t in trace:
            counts[t["failed"] or "passed"] = counts.get(t["failed"] or "passed", 0) + 1
        reason = (f"no candidate passes every gate (first failed gate: {counts})"
                  + ("; the amendment has already been used" if amended
                     else f"; amendment: analysis_minutes {rules['amendment']['analysis_minutes']}"))  # fmt: skip
        if not amended:
            proposals["analysis_minutes"] = {
                "value": rules["amendment"]["analysis_minutes"], "basis": "amendment",
                "rationale": "pre-registered amendment: " + reason}  # fmt: skip
    else:
        verdict = "GREEN"
        reason = f"chosen {chosen['key']}"
        edge, terms = TAG_DECISIONS[chosen["tag"]]
        why = (f"{chosen['key']}: reliability {chosen['reliability']:.2f} (noise-adjusted "
               f"{chosen['reliability_noise_adjusted']:.2f}), unique {chosen['unique_vs_all']:.2f}, "
               f"own-null false-positive rate {chosen['false_positive_rate']:.3f}")  # fmt: skip
        proposals["edge_ranking"] = {
            "value": edge,
            "basis": "evidence",
            "rationale": e_info["rationale"] + "; " + why,
        }
        if terms is not None:
            proposals["residual_terms"] = {
                "value": terms,
                "basis": "evidence",
                "rationale": g_info["rationale"],
            }
        for name, part in (
            ("topology_null", "null"),
            ("topology_aggregation", "agg"),
            ("primary_readout", "readout"),
        ):
            proposals[name] = {
                "value": KEY_TO_DECISION[name][chosen[part]],
                "basis": "evidence",
                "rationale": why,
            }
    proposals["aim2_mode"] = {
        "value": "confirmatory" if verdict == "GREEN" else "descriptive",
        "basis": "verdict",
        "rationale": f"pilot verdict {verdict}: "
        + ("the outcome tests are confirmatory" if verdict == "GREEN"
           else "pre-registered pivot, outcome analysis descriptive only"),
    }  # fmt: skip
    target = matching_target(rep, rules)
    if target is not None:
        proposals["matching_reliability_target"] = target
    for name, p in proposals.items():
        opts = cfg.decisions.options(name)
        free_form = bool(opts) and all(isinstance(o, str) and o.startswith("free-form") for o in opts)
        if not free_form and p["value"] not in opts:
            raise ValueError(f"proposed {name}={p['value']!r} not in its options {opts}")
        p["lock_command"] = (
            f'eegtda decisions lock {name} {p["value"]} --rationale "{p["rationale"]}"'
        )
    return {"verdict": verdict, "reason": reason, "chosen": chosen["key"] if chosen and verdict == "GREEN" else None,
            "signal": sig, "electrode": e_info, "proposals": proposals, "trace": trace}  # fmt: skip


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_plain(v) for v in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x


def run(cfg: Config, rules_path: Path | None = None) -> dict:
    paths = Paths.from_config(cfg)
    rules_path = rules_path or (cfg.root / "configs" / "pilot_rules.yaml")
    report_path = paths.pilot_dir / "pilot_report.json"
    rules = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    res = decide(rep, rules, cfg)
    meta = {"rules_sha256": _sha(rules_path), "pilot_report_sha256": _sha(report_path),
            "rules_version": rules.get("version")}  # fmt: skip
    head = {"verdict": res["verdict"], "reason": res["reason"], **meta}
    (paths.pilot_dir / "proposed_locks.yaml").write_text(
        yaml.safe_dump({**head, "proposals": _plain(res["proposals"])}, sort_keys=False, width=100),
        encoding="utf-8",
    )
    (paths.pilot_dir / "decide_trace.json").write_text(
        json.dumps(_plain({**head, **res}), indent=1), encoding="utf-8"
    )
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument(
        "--rules", default=None, help="default: configs/pilot_rules.yaml next to the config"
    )
    p.add_argument("--allow-proposed", action="store_true")
    a = p.parse_args(argv)
    cfg = Config.load(a.config, allow_proposed=a.allow_proposed)
    res = run(cfg, Path(a.rules) if a.rules else None)
    print(f"{res['verdict']}: {res['reason']}")
    for name, prop in res["proposals"].items():
        print(f"  {name} = {prop['value']}  [{prop['basis']}]  {prop['rationale']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
