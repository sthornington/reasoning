"""Give CUDA room for the first GB10 memory query under the existing GPU lock."""

import os
import stat
import sys
from pathlib import Path

from memory_watch import FLOOR, GIB, available

# The GB10 driver can fail to allocate its initial context while the host
# still reports ample reclaimable cache. Keep a margin before CUDA starts.
START = 14 * GIB
TARGET = 20 * GIB
# The large vLLM process failed its first device memory query with 20.7 GiB
# free. Reclaim clean buffers earlier for teacher launches only.
TEACHER_START = 48 * GIB
TEACHER_TARGET = 66 * GIB


def unused():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemFree:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Missing free page count")


def release(root, free=unused, *, start=START, target=TARGET):
    """Advise away clean cached pages of large project results only. Preserve files."""
    if free() >= start or available() < FLOOR:
        return 0
    candidates = []
    for suffix in ("*.bin", "*.gguf"):
        for path in root.rglob(suffix):
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode) and info.st_size >= 32 * 1024**2:
                candidates.append((info.st_mtime_ns, path))
    count = 0
    for _, path in sorted(candidates, reverse=True):
        if free() >= target:
            break
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                if stat.S_ISREG(os.fstat(fd).st_mode):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    count += 1
            finally:
                os.close(fd)
        except OSError:
            # The OS may ignore the hint. The separate host guard remains active.
            continue
    return count


def prepare_teacher(root, free=unused):
    return release(root, free, start=TEACHER_START, target=TEACHER_TARGET)


if __name__ == "__main__":
    before = unused()
    n = prepare_teacher(Path(".local/results/inquiry"))
    print(
        f"Teacher launch cache advice on {n} files, free {before / GIB:.1f} to {unused() / GIB:.1f} GiB",
        file=sys.stderr,
        flush=True,
    )
    os.execvp("docker", ["docker", *sys.argv[1:]])
