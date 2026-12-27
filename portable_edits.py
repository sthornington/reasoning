"""Replay the evidence decisions on the starting Q4 model and three matched transplants."""

import argparse
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

from binding_portable import BINS, checksum, weights
from compact_transfer import PATH_EDITS, model, verify
from condition_study import MODES, ROOT, RULE, SIZE, check, panel, protocol
from evaluate_gguf import check_template
from inquiry import write
from mac_core import server
from memory_watch import GIB, available
from portable_reasoning import export_info
from skills_probe import LAB
from width_study import SEEDS, read

SEED = SEEDS[0]
FMT = "Q4_K_M"
THREADS = 4
ARMS = {"joint": "Starting student", **PATH_EDITS}
BASE = ROOT / "cpu-edits"
COMPLETE = BASE / "complete.json"


def folder(arm):
    if arm not in ARMS:
        raise ValueError("Unknown CPU comparison")
    return BASE / model(SEED, arm)


def spec(arm):
    name = model(SEED, arm)
    info = export_info(name, FMT)
    if verify(name) != info["source"]:
        raise ValueError("Changed compact weights")
    return {
        "weights": info,
        "threads": THREADS,
        "protocol": protocol("test"),
        "slots": 1,
    }


def validate(state, arm, partial=False):
    meta = spec(arm)
    if state["spec"] != meta or (
        not partial
        and (type(state.get("peak_kib")) is not int or state["peak_kib"] <= 0)
    ):
        raise ValueError("Unmatched portable experiment")
    check(state, "test", "direct", meta["weights"]["sha256"], partial=partial)
    for r in state["rows"]:
        if (
            type(r["tokens"]) is not int
            or not 0 < r["tokens"] <= MODES["direct"]
            or type(r["done"]) is not bool
            or not isinstance(r["text"], str)
            or not math.isfinite(r["seconds"])
            or r["seconds"] <= 0
            or (not r["done"] and r["text"])
        ):
            raise ValueError("Invalid response accounting")
    return state["rows"]


def evaluate(arm):
    info = spec(arm)
    record = info["weights"]
    fp = record["sha256"]
    path = LAB / model(SEED, arm) / "portable" / (FMT + ".gguf")

    def verify_file():
        if path.stat().st_size != record["bytes"] or checksum(path) != fp:
            raise ValueError("Changed deployment file")

    verify_file()
    out = folder(arm)
    out.mkdir(parents=True, exist_ok=True)
    pending = out / "answers.partial"
    state = (
        read(pending)
        if pending.is_file()
        else {
            "spec": info,
            "model": fp,
            "protocol": info["protocol"],
            "mode": "direct",
            "rows": [],
        }
    )
    rows = validate(state, arm, partial=True)
    trials = panel("test")
    with (
        (out / "cpu.log").open("a") as log,
        server(
            path,
            str(BINS / "llama-server"),
            slots=1,
            log=log,
            cpu_threads=THREADS,
            show_buffers=True,
        ) as engine,
    ):
        check_template(engine)
        for q in trials[len(rows) :]:
            if available() < 28 * GIB:
                raise RuntimeError("Stopping secondary worker for host memory")
            begin = time.monotonic()
            ((answer, tokens, done),) = engine.generate(
                [(RULE, q.user)], MODES["direct"]
            )
            rows.append(
                {
                    "uid": q.uid,
                    "text": answer.strip() if done else "",
                    "done": done,
                    "tokens": tokens,
                    "seconds": time.monotonic() - begin,
                }
            )
            if len(rows) % SIZE == 0:
                write(pending, state)
                print("CPU evidence", arm, len(rows), len(trials), flush=True)
    verify_file()
    state["peak_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    validate(state, arm)
    write(out / "complete.json", state)


def run():
    BASE.mkdir(parents=True, exist_ok=True)
    identities = {}
    for arm in ARMS:
        name = model(SEED, arm)
        out = folder(arm) / "complete.json"
        if not out.is_file():
            if available() < 32 * GIB:
                raise RuntimeError("Insufficient headroom for offline deployment")
            verify(name)
            weights(name, FMT)
            # A fresh process excludes conversion and earlier models from peak RSS.
            subprocess.run(
                [sys.executable, "-u", str(Path(__file__).resolve()), arm], check=True
            )
        state = read(out)
        validate(state, arm)
        identities[arm] = state["spec"]["weights"]
    if (
        len({x["sha256"] for x in identities.values()}) != len(ARMS)
        or len({(x["bytes"], x["parameters"]) for x in identities.values()}) != 1
    ):
        raise ValueError("Files must have different weights and the same size")
    write(COMPLETE, identities)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS, nargs="?")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Set CUDA_VISIBLE_DEVICES='' for the CPU worker")
    if args.arm:
        evaluate(args.arm)
    else:
        run()
