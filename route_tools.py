"""Test autonomous and supplied-evidence decisions with the two standalone CPU files."""

import argparse
import asyncio
import os
from pathlib import Path

from binding_portable import BINS, SMALL_FORMATS, checksum, weights
from depth_fit import label
from evaluate_gguf import check_template
from inquiry import write
from mac_core import server
from memory_watch import GIB, available
from policy_public import MODES, verify
from policy_public import label as native
from research_trial import OUT, assess
from route_suffix import FMT, SEED, spec
from skills_probe import LAB, digest
from width_study import read

GROUP = Path("cpu-route-tools")
BASE = OUT / GROUP
PLAN = BASE / "plan.json"
DONE = BASE / "complete.json"
ARMS = ("weak", "base")
THREADS = 4


def group(fmt):
    if fmt == FMT:
        return GROUP
    if fmt not in SMALL_FORMATS:
        raise ValueError("Unsupported format")
    return GROUP / fmt


def location(fmt):
    return BASE if fmt == FMT else OUT / group(fmt)


def metadata(fmt=FMT):
    models = {}
    for arm in ARMS:
        name = label(SEED, arm)
        record = spec(arm, fmt)["weights"]
        if (
            record["source"] != verify(name)
            or read(OUT / native(name) / "complete.json")["model"] != record["source"]
        ):
            raise ValueError("Unverified route deployment")
        models[arm] = record
    if (
        len({m["sha256"] for m in models.values()}) != len(ARMS)
        or len({(m["bytes"], m["parameters"]) for m in models.values()}) != 1
    ):
        raise ValueError("Need two different files with matched dimensions")
    return {
        "models": models,
        "snapshots": {
            m: read(OUT / "teacher" / (m + ".json"))["digest"] for m in MODES
        },
        "threads": THREADS,
        "slots": 1,
    }


def validated(arm, specification, fmt=FMT):
    records = {}
    for m in MODES:
        ref = read(OUT / "teacher" / (m + ".json"))
        d = read(location(fmt) / arm / (m + ".json"))
        if (
            ref["digest"] != specification["snapshots"][m]
            or d["digest"] != ref["digest"]
            or d.get("limit", 24) != 24
            or [s["uid"] for s in d["rows"]] != [s["uid"] for s in ref["rows"]]
            or len(d["rows"]) != 24
            or any(
                type(s[k]) is not bool
                for s in d["rows"]
                for k in ("facts", "web", "correct", "done")
            )
            or any(
                s["correct"] and not (s["facts"] and s["web"] and s["done"])
                for s in d["rows"]
            )
        ):
            raise ValueError("Mismatched public run")
        records[m] = digest(d)
    return records


class Serial:
    def __init__(self, client):
        self.client = client
        self.count = 0

    def generate(self, prompts, budget):
        replies = []
        for p in prompts:
            if available() < 28 * GIB:
                raise RuntimeError("Stop CPU worker for headroom")
            (answer,) = self.client.generate([p], budget)
            replies.append(answer)
            self.count += 1
            if not self.count % 8:
                print("CPU tool actions", self.count, flush=True)
        return replies


async def evaluate(arm, plan, fmt=FMT):
    from mcp_client import connect

    record = plan["models"][arm]
    folder = location(fmt) / arm
    folder.mkdir(parents=True, exist_ok=True)
    path = LAB / label(SEED, arm) / "portable" / (fmt + ".gguf")

    def verify_file():
        if path.stat().st_size != record["bytes"] or checksum(path) != record["sha256"]:
            raise RuntimeError("Standalone file mismatch")

    verify_file()
    with (
        (folder / "server.log").open("a") as out,
        server(
            path, str(BINS / "llama-server"), slots=1, log=out, cpu_threads=THREADS
        ) as client,
    ):
        check_template(client)
        async with connect() as call:
            await assess(
                Serial(client),
                call,
                group(fmt) / arm,
                snapshot=plan["snapshots"]["independent"],
            )
    verify_file()
    return validated(arm, plan, fmt)


def run(fmt=FMT):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Requires CPU execution")
    plan = metadata(fmt)
    frozen = location(fmt) / "plan.json"
    if frozen.exists() and read(frozen) != plan:
        raise ValueError("Changed inputs")
    write(frozen, plan)
    results = {}
    for arm in ARMS:
        completed = location(fmt) / arm / "complete.json"
        if not completed.is_file():
            write(
                completed,
                {
                    "model": plan["models"][arm],
                    "records": asyncio.run(evaluate(arm, plan, fmt)),
                },
            )
        results[arm] = checked(arm, plan, fmt)
    write(location(fmt) / "complete.json", results)


def checked(arm, plan, fmt=FMT):
    saved = read(location(fmt) / arm / "complete.json")
    if plan != read(location(fmt) / "plan.json") or saved != {
        "model": plan["models"][arm],
        "records": validated(arm, plan, fmt),
    }:
        raise RuntimeError("Changed tools or deployment")
    return saved


SMALL_PLAN = BASE / "smaller-start.json"
SMALL_DONE = BASE / "smaller-complete.json"


def smaller():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Requires CPU execution")
    base = metadata()
    if read(DONE) != {a: checked(a, base) for a in ARMS}:
        raise ValueError("Missing reference run")
    plan = {"formats": list(SMALL_FORMATS), "reference": digest(base)}
    if SMALL_PLAN.exists() and read(SMALL_PLAN) != plan:
        raise ValueError("Changed size comparison")
    write(SMALL_PLAN, plan)
    for fmt in SMALL_FORMATS:
        for arm in ARMS:
            if available() < 32 * GIB:
                raise RuntimeError("Insufficient headroom for quantization")
            _, meta = weights(label(SEED, arm), fmt)
            ref = base["models"][arm]
            if (
                meta["bf16"] != ref["bf16"]
                or meta["source"] != ref["source"]
                or meta["parameters"] != ref["parameters"]
                or meta["bytes"] >= ref["bytes"]
            ):
                raise ValueError("Incomparable parent or file size")
        saved = location(fmt) / "plan.json"
        info = metadata(fmt)
        if saved.exists() and read(saved) != info:
            raise ValueError("Changed smaller export")
        write(saved, info)
    for fmt in SMALL_FORMATS:
        run(fmt)
    write(
        SMALL_DONE,
        {fmt: digest(read(location(fmt) / "complete.json")) for fmt in SMALL_FORMATS},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smaller", action="store_true")
    if parser.parse_args().smaller:
        smaller()
    else:
        run()
