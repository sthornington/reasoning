"""Measure independent inference before and after scale transfer on one machine."""

import fcntl

import lookup_trial as t
import residual_bench as bench
from width_study import read

FILES = {
    k: label for k, label in t.FILES.items() if k != "teacher" and k not in t.x.FITS
}
RUNTIME = t.x.ROOT / "cpu.json"


def job():
    from campaign import Work

    return Work(
        "second-lookup-cost",
        RUNTIME,
        ("env", "CUDA_VISIBLE_DEVICES=", "python3", "-u", "lookup_cost.py"),
        (t.x.DONE,),
    )


def spec():
    return bench.setup({k: t.e.rev.fingerprint(k) for k in FILES})


def report():
    from followups import row

    if not RUNTIME.exists():
        return []
    rows = bench.checked(read(RUNTIME), spec())
    table = []
    for k, label in FILES.items():
        runs = [r for r in rows if r["file"] == k]
        size = t.e.rev.student_file(k).stat().st_size
        table.append(
            row(
                label,
                f"{size:,}",
                *(f"{r['peak']:,.1f}" for r in runs),
                *(f"{r['seconds']:.2f}" for r in runs),
            )
        )
    return [
        "### What does the transfer cost at inference?",
        "",
        "Each file runs alone on three GB10 CPU threads. After warmup, use the same uncached prompt and generate exactly sixteen tokens. Reverse the order for the second pass. Peak resident memory includes the server. Two runs can expose large changes but cannot resolve small speed differences.",
        "",
        "| File | Bytes | Peak MiB 1 | Peak MiB 2 | Seconds 1 | Seconds 2 |",
        "|---|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]


if __name__ == "__main__":
    with RUNTIME.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cfg = spec()
        if not RUNTIME.exists():
            bench.run_suite(cfg, RUNTIME, t.e.rev.student_file)
        bench.checked(read(RUNTIME), cfg)
