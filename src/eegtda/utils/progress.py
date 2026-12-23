"""A progress bar for the long stages: patients done, time used, estimated time left.

No extra package (the secure side may not have tqdm). Workers leave one empty file per finished
patient (pipeline.py), and a thread in the main process counts them. In a terminal the line is
redrawn; when the output goes to a file, a new line is written every 10 %. Plain ASCII, no IDs.
"""

from __future__ import annotations

import shutil
import sys
import threading
import time
from typing import Callable


def duration(s: float) -> str:
    m = int(round(s / 60))
    return f"{int(s)} s" if s < 60 else f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


def line(label: str, done: int, total: int, new: int, elapsed: float, width: int = 30) -> str:
    """`new` = finished since this start; patients finished before a restart say nothing about speed."""
    share = done / total if total else 1.0
    n = int(width * share)
    left = "" if done >= total else ", estimating time left" if new < 1 else \
        f", about {duration(elapsed / new * (total - done))} left"  # fmt: skip
    return f"{label} [{'#' * n}{'-' * (width - n)}] {done}/{total} {share:4.0%} | {duration(elapsed)} used{left}"


class Progress:
    """with Progress("Stage 4", total, count): ...   `count()` = patients finished so far."""

    def __init__(self, label: str, total: int, count: Callable[[], int], every: float = 2.0, stream=None):
        self.label, self.total, self.count, self.every = label, total, count, every
        self.out = stream or sys.stdout
        self.live = bool(getattr(self.out, "isatty", lambda: False)())
        self.stop, self.width, self.shown = threading.Event(), 0, -1

    def _draw(self, last: bool = False) -> None:
        try:
            done = min(self.count(), self.total)
            step = 10 * done // max(self.total, 1)
            if not self.live and not last and step == self.shown:
                return
            self.shown = step
            s = line(self.label, done, self.total, done - self.first, time.monotonic() - self.t0)
            room = shutil.get_terminal_size().columns - 1
            if self.live and len(s) > room:  # a wrapped line cannot be redrawn: shorten the bar
                s = line(self.label, done, self.total, done - self.first, time.monotonic() - self.t0,
                         max(5, 30 - (len(s) - room)))[:room]  # fmt: skip
            self.width = min(max(self.width, len(s)), room)
            self.out.write("\r" + s.ljust(self.width) + ("\n" if last else "") if self.live else s + "\n")
            self.out.flush()
        except (OSError, ValueError):  # a closed window or a busy folder must never stop the study
            pass

    def _loop(self) -> None:
        while not self.stop.wait(self.every):
            self._draw()

    def __enter__(self) -> Progress:
        self.t0, self.first = time.monotonic(), self.count()
        self._draw()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop.set()
        self.thread.join()
        self._draw(last=True)
