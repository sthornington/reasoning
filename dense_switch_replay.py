"""Evaluate the distilled files with the original generation and search protocols."""

import sys
from functools import cache
from pathlib import Path

import dense_switch_trace as r
from binding_portable import checksum
from width_study import read

j, t, c = r.j, r.t, r.c
old = r.origin
SHORT, LONG, TOOLS = old.SHORT, old.LONG, t.TOOLS
MODES = (SHORT, TOOLS, LONG)
ROOT = r.ROOT / "trials"
SCRIPT = Path(__file__)


def marker(m, mode=SHORT):
    if mode not in MODES:
        raise ValueError("Unknown test")
    if m == c.BASE and mode == TOOLS:
        return t.t.original(c.W)
    if m in (c.BASE, t.WIDE):
        return old.marker(m, mode)
    if m not in (*r.MODES, c.RESET):
        raise ValueError("Unknown file")
    return ROOT / (mode + "-" + m + ".json")


def stamp():
    return {
        "new_fit": read(r.READY)["digest"],
        "replay": checksum(SCRIPT),
        "forms": checksum(old.SCRIPT),
        "search": checksum(t.SCRIPT),
    }


@cache
def stage():
    isolate = j.d.previous.isolate
    trial = isolate(old)
    tool = isolate(t)
    trial.t = tool
    trial.ROOT = tool.ROOT = ROOT
    trial.inputs = old.inputs
    tool.deployment = r.deployment
    trial.marker = tool.marker = marker
    original = trial.setup

    def setup(m, mode):
        cfg, w, paths = original(m, mode)
        return {**cfg, **stamp()}, w, paths

    trial.setup = setup
    reader = trial.checked

    def checked(m, mode=SHORT, file=None):
        if m in (c.BASE, t.WIDE):
            return old.checked(m, mode, file)
        return reader(m, mode, file)

    trial.checked = checked

    def cfg(m, mode):
        if mode != TOOLS:
            raise ValueError("Expected independent search")
        w, identity, _ = r.deployment(m)
        return {
            **t.t.prior.tool_config(w, t.t.u.PACK),
            **identity,
            **stamp(),
            "role": "forms-" + marker(m, TOOLS).stem,
        }

    tool.config = cfg
    # Searches require an exact reply rollback in the new direct-answer run.
    tool.checked = lambda m: checked(m, SHORT)
    return trial


def jobs(mode):
    from campaign import Work

    for m in (*r.MODES, c.RESET):
        deps = [r.READY, r.marker(c.RESET), marker(c.BASE, mode)]
        if mode != SHORT:
            deps.append(marker(c.RESET))
        if mode == LONG:
            deps.append(old.marker(c.RESET, LONG))
        if m == c.RESET:
            deps.extend(marker(k, mode) for k in r.MODES)
        yield Work(
            "forms-student-" + marker(m, mode).stem,
            marker(m, mode),
            (*j.c.d.job().command[:-2], SCRIPT.name, mode, m),
            tuple(deps),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        mode, m = sys.argv[1:]
        trial = stage()
        if mode == TOOLS:
            trial.t.tools(m)
        else:
            trial.run(m, mode)
