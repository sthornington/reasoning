"""Time the same request across the 3.22B source and four standalone Q4 cuts."""

import fcntl

import contrast_width as c
import residual_bench as bench
import trace_deploy as t
from width_study import read

ORDER = ("source", *c.STUDIES, "mixed_3072")
DEST = c.w.BASE / "contrast-runtime.json"


def resolve(arm):
    if arm not in ORDER:
        raise ValueError("Not in this benchmark")
    return t.LAB / t.MODELS[arm] / "portable" / (t.FMT + ".gguf")


def spec():
    c.checked(read(c.MARKER))
    return bench.setup({k: t.config(k)["model"] for k in ORDER})


if __name__ == "__main__":
    with DEST.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = spec()
        if not DEST.exists():
            bench.run_suite(plan, DEST, resolve)
        bench.checked(read(DEST), spec())
