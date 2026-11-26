"""Small backports so the pipeline runs on Python 3.9 (the secure environment's version)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any


def zip_strict(*iterables: Iterable[Any]) -> Iterator[tuple[Any, ...]]:
    """zip(..., strict=True) for Python 3.9: raise ValueError if the inputs differ in length."""
    sentinel = object()
    iterators = [iter(it) for it in iterables]
    while True:
        items = [next(it, sentinel) for it in iterators]
        if all(x is sentinel for x in items):
            return
        if any(x is sentinel for x in items):
            raise ValueError("zip_strict: arguments have different lengths")
        yield tuple(items)
