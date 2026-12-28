"""Evaluate mixed-width GGUF files in the independent inference process."""

import argparse
import asyncio

import criterion_trial as t
import held_rules as rules
import layer_allocation as a
import layer_runtime as runtime
import quick_reasoning as quick
import transfer_trial as tools
import venue_trial as v
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

e = t.e
INTACT = a.b.SOURCE
BASE = a.r.SOURCE
MODE = quick.MODE
FILES = {
    BASE: "Cut, stock",
    a.CONTROL: "Cut, array",
    INTACT: "Intact",
    **{k: label for k, label in a.ARMS.items() if k != a.CONTROL},
}


def marker(k):
    if k not in FILES:
        raise ValueError("Unknown deployment")
    return a.ROOT / k / "direct.json"


def file_info(k):
    if k == BASE:
        return a.b.path(k), a.b.checked(k)
    if k == INTACT:
        return a.b.o.path(k), a.b.o.checked(k)
    return a.path(k), a.checked(k)


def config(k):
    _, info = file_info(k)
    return {
        "version": 1,
        "model": info["sha256"],
        "mode": MODE,
        "limit": quick.BUDGET,
        "runtime": runtime.checked(),
        "array": k in a.ARMS,
        "batch": e.pr.BATCH,
        "context": e.pr.CONTEXT,
        "decision": digest((t.SYSTEM, t.panel(), v.SYSTEM, v.panel())),
        "reasoning": quick.spec(BASE)["panel"],
        "rules": rules.config(BASE, MODE)["inputs"],
        "catalog": tools.design(read(tools.x.h.SNAPSHOT)),
    }


def score(data):
    cost = data["buffers"]
    if (
        set(cost) != {"model", "KV", "compute"}
        or any(not 0 < x < 100000 for x in cost.values())
        or not 0 < data["seconds"] < 1e5
    ):
        raise ValueError("Invalid resources")
    return {
        "measure": t.score(data["measure"], MODE),
        "rooms": t.score(data["rooms"], MODE, questions=v.panel()),
        "logic": quick.score(data["logic"]),
        "rules": rules.score(data["rules"], MODE),
        "tools": tools.score(data["tools"], MODE, read(tools.x.h.SNAPSHOT)),
    }


def checked(k):
    doc = read(marker(k))
    if doc["config"] != config(k) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Unmatched allocation")
    result = score(doc["data"])
    return result, doc["data"]


def agreement(before, after):
    panels = ("measure", "rooms", "logic", "rules", "tools")
    return {key: digest(before[key]) == digest(after[key]) for key in panels}


async def deploy(k, mode, cfg, out, evaluator):
    path, _ = file_info(k)
    executable = runtime.SERVER if k in a.ARMS else runtime.BINS / "llama-server"
    out.parent.mkdir(parents=True, exist_ok=True)
    if checksum(path) != cfg["model"] or cfg["runtime"] != runtime.checked():
        raise ValueError("Changed GGUF")
    with (
        out.open("w") as f,
        e.server(
            path,
            str(executable),
            slots=e.pr.BATCH,
            log=f,
            show_buffers=True,
            context_per_slot=e.pr.CONTEXT,
        ) as client,
    ):
        e.pr.check_template(client)
        engine = e.Student(client, mode, e.pr.BATCH)
        data = await evaluator(engine, mode)
        data["seconds"] = sum(x[-1] for x in engine.engine.calls)
    if checksum(path) != cfg["model"] or cfg["runtime"] != runtime.checked():
        raise ValueError("Weights or loader changed")
    data["buffers"] = e.buffers(out.read_text(errors="replace"))
    return data


async def evaluate(engine, mode):
    return {
        "measure": await t.evaluate(engine, mode),
        "rooms": await v.evaluate(engine, mode),
        "logic": await quick.evaluate(engine, mode),
        "rules": await rules.evaluate(engine, mode),
        "tools": await tools.evaluate(engine, mode),
    }


async def run(k):
    cfg = config(k)
    data = await deploy(k, MODE, cfg, marker(k).with_suffix(".log"), evaluate)
    if config(k) != cfg:
        raise ValueError("Protocol changed")
    result = score(data)
    if k == a.CONTROL:
        print("Replay", agreement(checked(BASE)[1], data), flush=True)
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    if result != checked(k)[0]:
        raise ValueError("Independent replay mismatch")
    print(
        k,
        *(result[name]["known"] for name in ("measure", "rooms")),
        len(result["tools"]["tools"]),
        flush=True,
    )


def jobs():
    from campaign import Work

    yield Work("layer-runtime", runtime.DONE, ("python3", "layer_runtime.py"))
    for k in FILES:
        deps = [
            runtime.DONE,
            tools.marker("teacher", MODE),
            quick.marker("teacher"),
            rules.marker("teacher", MODE),
        ]
        if k in a.ARMS:
            deps.append(a.marker(k))
        if k == a.CONTROL:
            deps.append(marker(BASE))
        elif k != BASE:
            deps.append(marker(a.CONTROL))
        yield Work(
            "layer-trial-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "layer_trial.py",
                k,
            ),
            tuple(deps),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=FILES)
    asyncio.run(run(parser.parse_args().key))
