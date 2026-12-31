"""Replay both backgrounds and their single-site edits, including exact endpoint checks."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_scale_memory_confirm as second
import dense_scale_memory_trial as prior
import dense_scale_replay_panel as replay
import dense_scale_six_exchanges as d

SCRIPT = Path(__file__)
t, c, j = prior.t, prior.c, prior.j
TAG, OTHER = prior.TAG, "second"
FIRST, SECOND, TOOLS = prior.FIRST, prior.SECOND, prior.TOOLS
EARLY = FIRST, SECOND, TOOLS
ENDPOINTS = d.LEFT, d.RIGHT, c.RESET
layout = SimpleNamespace(
    j=j,
    c=c,
    ROOT=d.ROOT,
    READY=d.READY,
    ARMS=(d.LEFT, *d.ARMS, d.RIGHT),
    deployment=d.deployment,
    f=d.f,
)
controller = j.d.previous.isolate(prior.base)
controller.d = controller.controller.d = layout
controller.SCRIPT = controller.controller.SCRIPT = SCRIPT
experiment = controller.experiment


@cache
def stage(name):
    if name in EARLY:
        return experiment().panel(name).stage()
    if name not in (TAG, OTHER):
        raise ValueError("Unknown replay")
    view = j.d.previous.isolate(replay)
    view.t = t if name == TAG else second.other.study()
    view.TAG = name
    return view.build(layout, SCRIPT)


def original(name):
    if name == TAG:
        return prior.sealed()
    if name == OTHER:
        return second.stage()
    return prior.experiment().panel(name).stage()


def compare(name, m):
    if m not in ENDPOINTS:
        raise ValueError("Not a reference")
    a, b = original(name), stage(name)
    if name == TOOLS:
        old, new = a.t.tool_checked(m), b.t.tool_checked(m)
        if old[0] != new[0] or any(
            old[1]["data"][draw]["rows"] != new[1]["data"][draw]["rows"]
            for draw in ("first", "second")
        ):
            raise ValueError("Changed tool actions")
        return new
    old, new = a.checked(m, t.DIRECT), b.checked(m, t.DIRECT)
    if any(old[field] != new[field] for field in ("rows", "tokens")):
        raise ValueError("Changed endpoint replies")
    return new


def jobs(name):
    from campaign import Work

    if name in EARLY:
        mode = TOOLS if name == TOOLS else t.DIRECT
        for item in controller.jobs(name):
            if not item.key.startswith("entry-") or SCRIPT.name not in item.command:
                raise ValueError("Unexpected trial")
            yield Work(
                "exchange-six-" + item.key[6:],
                item.marker,
                item.command,
                (
                    *item.requires,
                    original(name).marker(c.RESET, mode),
                    stage(OTHER).marker(c.RESET),
                ),
            )
        return
    z = stage(name)
    deps = [d.READY, prior.sealed().marker(c.RESET), second.stage().marker(c.RESET)]
    if name == OTHER:
        deps.append(stage(TAG).marker(c.RESET))
    for m in (*layout.ARMS, c.RESET):
        yield Work(
            "exchange-six-" + name + "-" + m,
            z.marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, name, m),
            tuple(deps),
        )
        deps.append(z.marker(m))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        name, m = sys.argv[1:]
        z = stage(name)
        if name == TOOLS:
            z.t.tools(m)
        else:
            z.run(m, t.DIRECT)
        if m in ENDPOINTS:
            compare(name, m)
