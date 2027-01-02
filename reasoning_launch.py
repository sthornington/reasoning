"""Release only cold eligible project buffers under the existing native GPU lock."""

import os
import sys
from pathlib import Path

import teacher_cache as cache

PY_LOCK = ("flock", ".local/gpu.lock", "python3", "-Bu")


def prepare_command(cmd):
    if (
        tuple(cmd[:4]) != PY_LOCK
        or len(cmd) <= 4
        or not str(cmd[4]).startswith("dense_reasoning_")
    ):
        return cmd
    return (*PY_LOCK, "reasoning_launch.py", *cmd[4:])


def prepare():
    if cache.available() < cache.FLOOR + 12 * cache.GIB:
        raise RuntimeError("Insufficient memory for a separate native student")
    before = cache.unused()
    count = cache.release(Path(".local/results/inquiry"))
    print(
        "Native student cache advice",
        count,
        "files, free GiB",
        round(before / cache.GIB, 1),
        "to",
        round(cache.unused() / cache.GIB, 1),
        flush=True,
    )


if __name__ == "__main__":
    prepare()
    os.execv(sys.executable, [sys.executable, "-Bu", *sys.argv[1:]])
