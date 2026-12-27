"""Guard offline Torch workers on the GB10, where CPU and GPU share physical RAM."""

import subprocess
import sys
import time
from pathlib import Path

GIB = 1024**3
FLOOR = 24 * GIB


def available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Missing host memory counter")


def main(args):
    lowest = available()
    if lowest < FLOOR:
        raise RuntimeError("Host has less than 24 GiB available")
    with subprocess.Popen([sys.executable, "-u", *args]) as child:
        next_log = 0
        while child.poll() is None:
            left = available()
            lowest = min(lowest, left)
            if left < FLOOR:
                child.kill()
                child.wait()
                raise RuntimeError(
                    f"Stopped this worker at {left / GIB:.2f} GiB available to protect host memory"
                )
            if time.monotonic() >= next_log:
                print(
                    f"Host available {left / GIB:.1f} GiB, minimum {lowest / GIB:.2f} GiB",
                    file=sys.stderr,
                    flush=True,
                )
                next_log = time.monotonic() + 60
            try:
                return child.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        return child.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
