"""Match CPU batching on the GPU and time individual research commands."""

import argparse
import asyncio
import math
import time
from statistics import median

import precision_cpu as cpu
import precision_trial as trial
from binding_portable import buffers
from followups import row, wins
from inquiry import write
from research_trial import OUT, assess
from skills_probe import digest
from width_study import read

BASE = OUT / "gpu-serial"
ARMS = ("q4", "late", "early")


def setup(arm):
    if arm not in ARMS:
        raise ValueError("Unknown slot comparison")
    cfg = cpu.config(arm)
    cfg.update(threads=None, backend="gpu")
    return cfg


class Timer:
    def __init__(self, engine):
        self.engine = engine
        self.seconds = []

    def generate(self, requests, budget):
        out = []
        for r in requests:
            start = time.monotonic()
            (answer,) = self.engine.generate([r], budget)
            self.seconds.append(time.monotonic() - start)
            out.append(answer)
        return out


async def run(arm):
    from mcp_client import connect

    cfg = setup(arm)
    model = (
        cpu.patch.BASE / (cpu.patch.FMT + ".gguf")
        if arm == "q4"
        else cpu.patch.file(arm)
    )
    d = BASE / arm
    plan = d / "plan.json"
    if plan.exists() and read(plan) != cfg:
        raise ValueError("Changed slot control")
    write(plan, cfg)
    log = d / "server.log"
    if cpu.checksum(model) != cfg["model"]:
        raise ValueError("Changed file")
    resumed = any((d / (mode + ".json")).exists() for mode in cpu.study.MODES)
    with (
        log.open("w") as stream,
        cpu.server(
            model,
            str(cpu.BINS / "llama-server"),
            slots=1,
            log=stream,
            show_buffers=True,
        ) as engine,
    ):
        cpu.check_template(engine)
        timer = Timer(engine)
        async with connect() as call:
            await assess(
                timer,
                call,
                d.relative_to(OUT),
                snapshot=cfg["snapshot"],
                instructions=cpu.study.instructions()[cpu.CONDITION],
                include_staged=False,
            )
    usage = buffers(log.read_text(errors="replace"))
    if set(usage) != {"model", "compute", "KV"} or cpu.checksum(model) != cfg["model"]:
        raise ValueError("Missing GPU buffers or model changed")
    data = cpu.checked_logs(d, cfg)
    write(
        d / "complete.json",
        {
            "spec": cfg,
            "digest": digest(data),
            "buffers": usage,
            "seconds": [] if resumed else timer.seconds,
        },
    )


def jobs():
    from campaign import Work

    for arm in ARMS:
        dep = cpu.study.done("fit-q4") if arm == "q4" else trial.done(arm)
        yield Work(
            "precision-serial-" + arm,
            BASE / arm / "complete.json",
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "precision_serial.py",
                arm,
            ),
            (dep, cpu.BASE / arm / "complete.json"),
        )


def report():
    rows = []
    for arm in ARMS:
        folder = BASE / arm
        marker = folder / "complete.json"
        if not marker.is_file():
            continue
        cfg = setup(arm)
        record = read(marker)
        data = cpu.checked_logs(folder, cfg)
        if record["spec"] != cfg or digest(data) != record["digest"]:
            raise ValueError("Changed slot comparison")
        cpu_answers = cpu.verify(arm)["independent"]["rows"]
        if arm == "q4":
            ref = cpu.study.verify("fit-q4", cpu.study.setup("fit-q4"))
        else:
            ref = trial.results(arm, trial.config(arm))[0]
        old = wins(ref[cpu.CONDITION]["independent"]["rows"])
        now = wins(data["independent"]["rows"])
        host = wins(cpu_answers)
        times = record["seconds"]
        if times and (
            not 48 <= len(times) <= 96
            or not all(math.isfinite(v) and v > 0 for v in times)
        ):
            raise ValueError("Unexpected command timings")
        rows.append(
            row(
                "Q4 reference" if arm == "q4" else cpu.patch.ARMS[arm][0],
                len(old),
                len(now),
                len(host),
                len(now & host),
                len(old - now),
                len(now - old),
                len(wins(data["supplied"]["rows"])),
                f"{sum(record['buffers'].values()):,.0f}",
                f"{median(times) * 1000:.1f}" if times else "–",
            )
        )
    if not rows:
        return []
    return [
        "### How much does the number of simultaneous requests matter?",
        "",
        "Use the same model files, short instructions, final example and evidence. Compare 24 GPU slots with one GPU slot, then compare one slot on each backend. Shared counts decisions correct on both single-slot runs. Lost and Gained compare the single GPU slot with the 24-slot run. Slot count also changes cache allocation and reuse. All scores are out of 24.",
        "",
        "GPU MiB sums reported model, cache and compute buffers for one slot. The final column gives the median time for one serial model reply on the GB10, including tokenization and local HTTP calls across autonomous and supplied prompts. It excludes server startup and source retrieval. It is not end-to-end task latency.",
        "",
        "| BF16 tensors | GPU 24 | GPU 1 | CPU 1 | Shared | Lost | Gained | GPU 1 supplied | GPU MiB | Median ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    asyncio.run(run(p.parse_args().arm))
