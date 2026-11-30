"""Stage 8 (pipeline v2): validation outside the secure side, on the masked pilot export.

    python -m eegtda.validation run results/export/pilot --config configs/local.yaml --jobs 4
    python -m eegtda.validation chain --config configs/local_npz.yaml      (development data only)
    eegtda run 8 --config ...   = `run` on <results>/export/pilot

`run` reads the export (validation/spec.py), simulates cohorts matched to it (validation/simulate.py),
runs the real Stage 9 code on them and applies configs/validation_rules.yaml
(validation/experiments.py). It writes to results/validation/:
  report.json            rates with Wilson CIs, power, smallest detectable effect, rule trace
  recommendations.yaml   outcome-blind settings to bring in before locking (text)
  stage8_error_rates.png/.pdf, stage8_power.png/.pdf
No outcome is used: only group sizes. `chain` plants rings or cliques in real development windows
and runs Stage 9 end to end (validation/chain.py); its result goes to chain.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.utils.logging import get_logger

log = get_logger("validation")


def _plain(x: Any) -> Any:
    from eegtda.stats.stage import _plain as plain

    return plain(x)


def fallback_key(cfg: Config) -> str | None:
    from eegtda.stats.data import decision_values
    from eegtda.topology.candidates import primary_key

    try:
        return primary_key(decision_values(cfg))
    except Exception:  # noqa: BLE001 (undecided: the export or --key must name the candidate)
        return None


def run_validation(cfg: Config, export_dir: Path, out: Path, rules_path: Path, key: str | None = None,
                   jobs: int = 1, n_sims: int | None = None) -> dict:  # fmt: skip
    from eegtda.validation.experiments import validate
    from eegtda.validation.plots import error_rates, power_curve
    from eegtda.validation.spec import load_spec

    rules = yaml.safe_load(Path(rules_path).read_text(encoding="utf-8"))
    if n_sims:
        rules["simulations"]["n_sims"] = int(n_sims)
    spec = load_spec(
        export_dir, key=key, subset=rules["simulations"]["subset"], fallback_key=fallback_key(cfg)
    )
    log.info(
        "Stage 8 on %s: %d patients %s, reliability %.2f",
        spec.key,
        spec.n,
        spec.groups,
        spec.reliability,
    )
    report = validate(cfg, spec, rules, jobs=jobs, log=log.info)
    report["rules_file"] = str(rules_path)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(_plain(report), indent=1), encoding="utf-8")
    rec = {"# Stage 8 recommendations": f"candidate {spec.key}; bring in before locking",
           **{k: v["value"] for k, v in report["recommendations"].items()}}  # fmt: skip
    basis = {k: v["basis"] for k, v in report["recommendations"].items()}
    (out / "recommendations.yaml").write_text(
        yaml.safe_dump(rec, sort_keys=False) + "\n# basis:\n"
        + "".join(f"#   {k}: {b}\n" for k, b in basis.items()), encoding="utf-8")  # fmt: skip
    band = rules["calibration"]["band"]
    error_rates(_plain(report), band, out)
    power_curve(_plain(report), out)
    return report


def run(cfg: Config, patient_id: str | None = None) -> None:
    paths = Paths.from_config(cfg)
    run_validation(cfg, paths.results / "export" / "pilot", paths.validation_dir,
                   paths.root / "configs" / "validation_rules.yaml")  # fmt: skip
