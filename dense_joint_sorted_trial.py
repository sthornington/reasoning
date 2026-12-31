"""Evaluate the single-file, rank-preserving edits through complete tool and reasoning trials."""

import sys
from functools import cache
from pathlib import Path

import dense_joint_native as patch
import dense_joint_trial as endpoints
from binding_portable import checksum
from width_study import read

e = patch.e
d = e.d
SCRIPT = Path(__file__)


def pin(w, m):
    return e.c.load(e.DONE, e.config())["files"][e.key(w, m)]


def identities(w, m):
    return {
        **pin(w, m),
        "sort": checksum(SCRIPT),
        "driver_exchange": checksum(Path(endpoints.__file__)),
        "fitted": read(e.DONE)["digest"],
        "native": read(patch.marker(w))["digest"],
        "exploratory": True,
        "label": e.key(w, m),
    }


@cache
def stage():
    trial = d.previous.isolate(endpoints)
    trial.j = e
    trial.identities = identities
    trial.pin = pin
    return trial


def jobs():
    from campaign import Work

    t = stage()
    gpu = (*e.c.d.job().command[:-2], SCRIPT.name)
    for m in e.ARMS:
        for w in e.WIDTHS:
            deps = [e.DONE, patch.marker(w), endpoints.tool_marker(w, e.EARLY)]
            if m == e.RESTORE:
                deps.extend(t.tool_marker(w, a) for a in e.EDITS)
            if w == e.NARROW:
                deps.append(t.tool_marker(e.WIDE, m))
            yield Work(
                "sort-tool-" + e.key(w, m),
                t.tool_marker(w, m),
                (*gpu, t.TOOLS, w, m),
                tuple(deps),
            )
    for m in e.EDITS:
        for w in e.WIDTHS:
            deps = [
                e.DONE,
                patch.marker(w),
                t.tool_marker(w, m),
                t.tool_marker(w, e.RESTORE),
                endpoints.marker(w, e.EARLY),
                d.TEACHER,
                d.SEAL,
                d.INPUTS,
                d.f.p.READY,
            ]
            if w == e.NARROW:
                deps.append(t.marker(e.WIDE, m))
            yield Work(
                "sort-reason-" + e.key(w, m),
                t.marker(w, m),
                (*gpu, "reason", w, m),
                tuple(deps),
            )


def run(task, w, m):
    t = stage()
    if task == t.TOOLS and m in e.ARMS:
        return t.tools(w, m)
    if task == "reason" and m in e.EDITS:
        return t.runner().run(w, m)
    raise ValueError("Unregistered experiment")


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
