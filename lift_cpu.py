"""Independent CPU verification of the lifted model on the short MCP catalog."""

import asyncio
import os

import card_order_fit as order
import lift_intact as l
import transfer_trial as t
from binding_portable import BINS, checksum
from inquiry import write
from mac_core import server, verify_adapter
from skills_probe import digest
from width_study import read

ORIGINAL = ("lift-mapped", l.RECIPIENT)
ARMS = (*ORIGINAL, *order.arms("intact"))
MODE = "direct"
SLOTS, THREADS = 4, 8


def marker(k):
    if k not in ARMS:
        raise ValueError("Unknown control")
    return l.ROOT / ("cpu-" + k + ".json")


def config(k):
    marker(k)
    parent = t.config(l.RECIPIENT, MODE)
    if parent["model"] != l.config()["model"]:
        raise ValueError("Wrong model")
    return {
        **parent,
        "device": "cpu",
        "slots": SLOTS,
        "threads": THREADS,
        "server": checksum(BINS / "llama-server"),
        "adapter": order.info(k)["sha256"]
        if k in order.FILES
        else l.checked()[k]["sha256"]
        if k in l.FILES
        else None,
    }


def checked(k):
    rec = read(marker(k))
    data = rec["data"]
    if (
        config(k) != rec["config"]
        or digest(data) != rec["digest"]
        or not 0 < data["seconds"] < 1e5
    ):
        raise ValueError("Different CPU comparison")
    return t.score(data["rows"], MODE, read(t.x.h.SNAPSHOT))


def run(k):
    cfg = config(k)
    if checksum(l.MODEL) != cfg["model"]:
        raise ValueError("Wrong base")
    adapter = order.path(k) if k in order.FILES else l.path(k) if k in l.FILES else None
    if adapter and checksum(adapter) != cfg["adapter"]:
        raise ValueError("Different CPU adapter")
    with (
        marker(k).with_suffix(".log").open("w") as log,
        server(
            l.MODEL,
            str(BINS / "llama-server"),
            slots=SLOTS,
            log=log,
            context_per_slot=t.e.pr.CONTEXT,
            adapter=adapter,
            cpu_threads=THREADS,
        ) as client,
    ):
        if adapter:
            verify_adapter(client, adapter)
        t.e.pr.check_template(client)
        engine = t.e.Student(client, MODE, SLOTS)
        rows = asyncio.run(t.evaluate(engine, MODE))
        if adapter:
            verify_adapter(client, adapter)
    data = {"rows": rows, "seconds": sum(call[-1] for call in engine.engine.calls)}
    expected = t.score(rows, MODE, read(t.x.h.SNAPSHOT))
    if cfg != config(k) or checksum(l.MODEL) != cfg["model"]:
        raise ValueError("Model changed")
    write(marker(k), {"config": cfg, "digest": digest(data), "data": data})
    if checked(k) != expected:
        raise ValueError("Scoring mismatch")
    print(k, expected["first"], len(expected["tools"]), expected["read"], flush=True)


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Expected an isolated CPU run")
    for arm in ARMS:
        if arm in order.FILES and not order.marker("intact").is_file():
            continue
        if marker(arm).is_file():
            checked(arm)
        else:
            run(arm)
