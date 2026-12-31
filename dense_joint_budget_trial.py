"""Repeat tools, reasoning and game controls for matched feed-forward cuts."""

import sys
from functools import cache
from pathlib import Path

import dense_channel_trial as previous
import dense_joint_budget as b
from binding_portable import checksum
from width_study import read

d, j = b.j.d, b.j
SCRIPT = Path(__file__)
TOOLS, RELOAD = previous.TOOLS, previous.RELOAD


def identities(w, m):
    if m == RELOAD:
        m = b.BASE
    b.key(w, m)
    return {
        **b.c.load(b.DONE, b.config())["files"][w],
        "budget": checksum(SCRIPT),
        "protocol_driver": checksum(previous.SCRIPT),
        "exports": read(b.DONE)["digest"],
        "label": b.key(w, m),
        "exploratory": True,
    }


@cache
def stage():
    trial = d.previous.isolate(previous)
    trial.a, trial.EDITS, trial.BROAD = b, (b.BASE,), (b.BASE,)
    trial.identities = identities
    return trial


def jobs():
    from campaign import Work

    yield b.job()
    t = stage()
    gpu = (*b.c.d.job().command[:-2], SCRIPT.name)
    for m in (b.BASE, RELOAD):
        for w in b.WIDTHS:
            deps = [b.DONE]
            if m == RELOAD:
                deps.extend(t.tool_marker(k, b.BASE) for k in b.WIDTHS)
            yield Work(
                "joint-budget-tools-" + w + "-" + m,
                t.tool_marker(w, m),
                (*gpu, TOOLS, w, m),
                tuple(deps),
            )
    for w in b.WIDTHS:
        yield Work(
            "joint-budget-reason-" + w,
            t.marker(w, b.BASE),
            (*gpu, "reason", w, b.BASE),
            (
                b.DONE,
                t.tool_marker(w, b.BASE),
                t.tool_marker(w, RELOAD),
                d.TEACHER,
                d.SEAL,
                d.INPUTS,
                d.f.p.READY,
            ),
        )


def run(task, w, m):
    t = stage()
    b.checked()
    if task == TOOLS:
        return t.tools(w, m)
    if task == "reason":
        return t.runner().run(w, m)
    raise ValueError("Unexpected trial")


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
