"""Files that survive an interruption, and a lock against starting the study twice."""

from __future__ import annotations

import errno
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

import numpy as np


@contextmanager
def whole(path: Path) -> Iterator[IO[bytes]]:
    """Write to a temporary file that replaces `path` only when it is complete, so that a crash never
    leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        yield f
    os.replace(tmp, path)


def save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    with whole(path) as f:
        np.savez_compressed(f, **arrays)


def only_one(path: Path) -> IO[str] | None:
    """A lock held until this program ends, however it ends; None if another one holds it. Keep the result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a", encoding="utf-8")  # noqa: SIM115 - must stay open
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        if e.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            f.close()
            return None
        print("note: this drive has no file locks, so a second start would not be noticed")
    return f
