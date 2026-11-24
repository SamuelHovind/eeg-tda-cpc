#!/usr/bin/env python3
"""Which Python and which analysis packages does this machine have?  Prints versions only.

SINGLE FILE, standard library only. Reads no data and writes nothing: it only tries to import a
list of packages and prints Python/OS/CPU information.

Usage:
    python env_check.py
"""

from __future__ import annotations

import importlib
import os
import platform
import sys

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


def main() -> int:
    print(
        f"python {platform.python_version()}  ({platform.python_implementation()}, {platform.machine()})"
    )
    print(f"os {platform.system()} {platform.release()}   cpu cores {os.cpu_count()}")
    for name in PACKAGES:
        try:
            module = importlib.import_module(name)
            print(f"  {name:<12} {getattr(module, '__version__', 'installed (no version)')}")
        except ImportError:
            print(f"  {name:<12} -")
        except Exception as exc:  # a broken install should not stop the report
            print(f"  {name:<12} import failed ({type(exc).__name__})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
