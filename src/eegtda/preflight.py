"""Preflight check before the first real-data run. Read-only; prints counts only.

  python -m eegtda.preflight --config CFG

Checks: Python and package versions, free disk, metadata.csv readable with
the configured columns, how many listed EDF and JSON files exist, and from the JSON sidecars how
many recordings have all 19 channels, their sampling rates and units. Exit code 1 if something
blocks Stage 0.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import sys
from collections import Counter

from eegtda.cohort.metadata import (
    _PathResolver,
    data_root,
    layout_features,
    read_channels,
    read_metadata,
)
from eegtda.config import Config


def _mask(n: int) -> str:
    return "<5" if 0 < n < 5 else str(n)


def main(argv: list[str] | None = None, cfg: Config | None = None) -> int:
    if cfg is None:
        ap = argparse.ArgumentParser(prog="python -m eegtda.preflight")
        ap.add_argument("--config", default="configs/viking.yaml")
        cfg = Config.load(ap.parse_args(argv).config)
    ok = True
    import numpy
    import scipy

    try:
        import joblib  # noqa: F401
        import pyarrow  # noqa: F401
        import ripser  # noqa: F401
        import sklearn  # noqa: F401
    except ImportError as e:
        print(f"BLOCKING: package {e.name} is missing")
        return 1
    print(f"python {platform.python_version()}, numpy {numpy.__version__}, scipy {scipy.__version__}")
    from eegtda.paths import Paths

    big = Paths.from_config(cfg).interim  # the cleaned signals take almost all the space
    big.mkdir(parents=True, exist_ok=True)
    print(f"free disk for the cleaned signals: {shutil.disk_usage(big).free / 1e9:.1f} GB")
    try:
        md = read_metadata(cfg)
    except Exception as e:  # noqa: BLE001
        print(f"BLOCKING: metadata.csv: {type(e).__name__}: {e}")
        return 1
    print(f"metadata rows: {_mask(len(md))}, patients: {_mask(md['patient_key'].nunique())}")
    resolve = _PathResolver(data_root(cfg))
    edf = [resolve(v) for v in md["edf_file"]]
    js = [resolve(v) for v in md["json_file"]]
    used = Counter(p for p, _ in {(p, k) for p, k in zip(edf, md["patient_key"]) if p is not None})
    n_edf, n_js = sum(p is not None for p in edf), sum(p is not None for p in js)
    print(f"EDF files found: {_mask(n_edf)} of {_mask(len(edf))}; JSON sidecars: {_mask(n_js)} of {_mask(len(js))}")
    if resolve.ambiguous:
        print(f"files counted as not found because several share the name: {_mask(resolve.ambiguous)}")
    if max(used.values(), default=0) > 1:
        print(f"EDF files listed for more than one patient (left out): {_mask(sum(v > 1 for v in used.values()))}")
    limit = float(cfg.cohort.max_problem_share)
    for n, total in ((n_edf, len(edf)), (n_js, len(js))):
        ok &= n >= (1 - limit) * total  # Stage 0 stops above this share
    days = {float(d) for d in cfg.cohort.analysis_days}
    chosen, need_h = 0, 0.0
    complete, fs, units, issues, bad = 0, Counter(), Counter(), Counter(), 0
    for p, day in zip(js, md["days_from_arrest"]):
        if p is None:
            continue
        try:
            f = layout_features(read_channels(p), cfg.dataset.channel_aliases)
        except Exception:  # noqa: BLE001
            bad += 1
            continue
        complete += bool(f["eeg_complete"])
        if f["eeg_complete"] and day in days:
            chosen += 1
            need_h += (f["json_duration_s"] if f["json_duration_s"] == f["json_duration_s"] else 0.0) / 3600
        fs[f["eeg_fs_hz"]] += 1
        units[f["eeg_unit"] or "?"] += 1
        if f["layout_issue"]:
            issues[f["layout_issue"]] += 1
    print(f"sidecars with all 19 EEG channels: {_mask(complete)}; unreadable: {_mask(bad)}")
    there = sum(f.stat().st_size for f in big.rglob("*") if f.is_file()) / 1e9  # from an earlier start
    need_gb = max(need_h * 3600 * 19 * cfg.preprocessing.target_sfreq_hz * 4 / 1e9 - there, 0) + 10
    free = shutil.disk_usage(big).free / 1e9
    print(f"of these files, on day {min(cfg.cohort.analysis_days)}-{max(cfg.cohort.analysis_days)}: {_mask(chosen)}, "
          f"{need_h:.0f} hours; disk still needed: about {need_gb:.0f} GB")  # fmt: skip
    if need_gb > free:
        print("BLOCKING: not enough free disk; set other folders under `paths` in the config")
        ok = False
    print("sampling rates (Hz): " + ", ".join(f"{k:g}: {_mask(v)}" for k, v in fs.most_common(6)))
    print("units: " + ", ".join(f"{k}: {_mask(v)}" for k, v in units.most_common(6)).encode("ascii", "replace").decode())
    if issues:
        print("layout issues: " + ", ".join(f"{k}: {_mask(v)}" for k, v in issues.most_common()))
    ok &= chosen > 0
    print("preflight " + ("OK" if ok else "BLOCKING problems above"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
