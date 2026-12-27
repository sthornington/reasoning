"""Test autonomous and supplied-evidence decisions with the two standalone CPU files."""

import asyncio
import os
from pathlib import Path

from binding_portable import BINS, checksum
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


def metadata():
    models = {}
    for arm in ARMS:
        name = label(SEED, arm)
        record = spec(arm, FMT)["weights"]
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


def validated(arm, specification):
    records = {}
    for m in MODES:
        ref = read(OUT / "teacher" / (m + ".json"))
        d = read(BASE / arm / (m + ".json"))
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


async def evaluate(arm, plan):
    from mcp_client import connect

    record = plan["models"][arm]
    folder = BASE / arm
    folder.mkdir(parents=True, exist_ok=True)
    path = LAB / label(SEED, arm) / "portable" / (FMT + ".gguf")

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
                GROUP / arm,
                snapshot=plan["snapshots"]["independent"],
            )
    verify_file()
    return validated(arm, plan)


def run():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Requires CPU execution")
    plan = metadata()
    if PLAN.exists() and read(PLAN) != plan:
        raise ValueError("Changed inputs")
    write(PLAN, plan)
    results = {}
    for arm in ARMS:
        completed = BASE / arm / "complete.json"
        if not completed.is_file():
            write(
                completed,
                {
                    "model": plan["models"][arm],
                    "records": asyncio.run(evaluate(arm, plan)),
                },
            )
        results[arm] = checked(arm, plan)
    write(DONE, results)


def checked(arm, plan):
    saved = read(BASE / arm / "complete.json")
    if plan != read(PLAN) or saved != {
        "model": plan["models"][arm],
        "records": validated(arm, plan),
    }:
        raise RuntimeError("Changed tools or deployment")
    return saved


if __name__ == "__main__":
    run()
