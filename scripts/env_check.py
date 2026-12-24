#!/usr/bin/env python3
"""Which Python and which analysis packages does this machine have?  Prints versions only.

SINGLE FILE, standard library only. Reads no data and writes nothing: it only tries to import a
list of packages and prints Python/OS/CPU information, then whether this Python can run the
pipeline: Python >= 3.9 and a 64-bit build (a 32-bit Python is limited to about 2 GB of memory,
too little for Stages 1-3). Exit code 1 if not. Runs on old Pythons too, so it can say so.

Usage:
    python env_check.py
"""

from __future__ import annotations

import importlib
import os
import platform
import sys

MIN_PYTHON = (3, 9)

PACKAGES = (
    "numpy",
    "scipy",
    "pandas",
    "pyarrow",
    "ripser",
    "gudhi",
    "sklearn",
    "statsmodels",
    "matplotlib",
    "yaml",
    "mne",
)


def suitability() -> list[str]:
    """Problems that stop the pipeline from running on this Python (empty list = fine)."""
    problems = []
    if sys.version_info[:2] < MIN_PYTHON:
        problems.append(
            f"Python {platform.python_version()} is too old: the pipeline needs "
            f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer"
        )
    if sys.maxsize <= 2**32:
        problems.append(
            "this is a 32-bit Python: install a 64-bit Python (32-bit is limited to about 2 GB)"
        )
    return problems


REQUIRED = ("numpy", "scipy", "pandas", "pyarrow", "yaml", "joblib", "ripser", "sklearn")  # the rest: plots, tests


def missing() -> list[str]:
    out = []
    for name in REQUIRED:
        try:
            importlib.import_module(name)
        except Exception:  # noqa: BLE001 - a broken install counts as missing
            out.append(name)
    return out


def main() -> int:
    bits = 64 if sys.maxsize > 2**32 else 32
    print(
        f"python {platform.python_version()}  ({platform.python_implementation()}, {platform.machine()}, {bits}-bit)"
    )
    print(f"executable {sys.executable}")
    print(f"os {platform.system()} {platform.release()}   cpu cores {os.cpu_count()}")
    for name in PACKAGES:
        try:
            module = importlib.import_module(name)
            print(f"  {name:<12} {getattr(module, '__version__', 'installed (no version)')}")
        except ImportError:
            print(f"  {name:<12} -")
        except Exception as exc:  # a broken install should not stop the report
            print(f"  {name:<12} import failed ({type(exc).__name__})")
    problems = suitability() + [f"required package missing or broken: {m}" for m in missing()]
    if problems:
        for p in problems:
            print(f"NOT SUITABLE: {p}")
        return 1
    print(f"OK for the pipeline: Python >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}, 64-bit, required packages present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
