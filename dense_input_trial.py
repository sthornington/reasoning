"""Independently exercise single-site exports, restoring Joint rather than Search."""

import sys
from functools import cache
from pathlib import Path

import dense_input_site as u
import dense_joint_trial as base
from binding_portable import checksum
from width_study import read

d, j = u.d, u.j
SCRIPT = Path(__file__)
TOOLS = base.TOOLS
ORDER = (u.a.FIT, u.a.CENTER, u.a.SHUFFLE, u.RESTORE)


def pin(w, m):
    return u.c.load(u.DONE, u.config())[u.key(w, m)]


def identities(w, m):
    return {
        "label": u.key(w, m),
        "program": checksum(SCRIPT),
        "driver": checksum(base.SCRIPT),
        "selection": read(u.DONE)["digest"],
        "exploratory": True,
        **pin(w, m),
    }


def tool_config(w, m):
    cfg = base.tool_config(w, j.JOINT)
    if any(
        cfg[k] != pin(w, u.RESTORE)[k]
        for k in ("model", "adapter", "parameters", "bytes")
    ):
        raise ValueError("Changed Joint baseline")
    return {**cfg, **identities(w, m), "role": "single-" + u.key(w, m)}


def tool_checked(w, m, file=None):
    doc = read(file or stage().tool_marker(w, m))
    results = base.s.t.groups(doc, tool_config(w, m))
    if m == u.RESTORE:
        base.tool_checked(w, j.JOINT)
        old = read(base.tool_marker(w, j.JOINT))
        if base.s.t.replay(doc, "direct") != base.s.t.replay(old, "direct"):
            raise ValueError("Joint did not repeat")
    return results


@cache
def stage():
    study = d.previous.isolate(base)
    study.j = u
    study.pin, study.identities = pin, identities
    study.tool_config, study.tool_checked = tool_config, tool_checked
    return study


def jobs():
    from campaign import Work

    t = stage()
    gpu = (*u.c.d.job().command[:-2], SCRIPT.name)
    for m in ORDER:
        for w in u.WIDTHS:
            deps = [u.DONE, base.tool_marker(w, j.JOINT)]
            if m == u.RESTORE:
                deps.extend(t.tool_marker(w, v) for v in u.EDITS)
            if w == u.a.NARROW:
                deps.append(t.tool_marker(u.a.WIDE, m))
            yield Work(
                "single-tools-" + u.key(w, m),
                t.tool_marker(w, m),
                (*gpu, TOOLS, w, m),
                tuple(deps),
            )
    for m in ORDER[:-1]:
        for w in u.WIDTHS:
            deps = [
                u.DONE,
                base.marker(w, j.JOINT),
                t.tool_marker(w, u.RESTORE),
                t.tool_marker(w, m),
                d.TEACHER,
                d.SEAL,
                d.INPUTS,
                d.f.p.READY,
            ]
            if w == u.a.NARROW:
                deps.append(t.marker(u.a.WIDE, m))
            yield Work(
                "single-reason-" + u.key(w, m),
                t.marker(w, m),
                (*gpu, "reason", w, m),
                tuple(deps),
            )


def run(task, w, m):
    t = stage()
    u.checked()
    if task == TOOLS and m in ORDER:
        return t.tools(w, m)
    if task == "reason" and m in u.EDITS:
        tool_checked(w, u.RESTORE)
        return t.runner().run(w, m)
    raise ValueError("Unsupported action")


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
