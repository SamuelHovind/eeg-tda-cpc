"""Every module must import without the heavy scientific stack (lazy imports)."""

import importlib
import pkgutil

import eegtda


def test_import_all_modules():
    names = [m.name for m in pkgutil.walk_packages(eegtda.__path__, prefix="eegtda.")]
    assert len(names) > 40
    for name in names:
        importlib.import_module(name)
