"""Minimal logging setup."""

from __future__ import annotations

import logging


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(f"eegtda.{name}")
    if not logging.getLogger("eegtda").handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root = logging.getLogger("eegtda")
        root.addHandler(handler)
        root.setLevel(logging.INFO)
    return logger
