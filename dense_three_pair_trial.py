"""Regenerate unaided answers and autonomous searches with individual row edits."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_pair_write as w
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student

t, m, C = w.t, w.m, w.SMALL
SCRIPT = Path(__file__)
ROOT = w.ROOT / "generation"
TOOLS = t.TOOL
PANELS = (*t.LOGIC, TOOLS)
PRIMARY = (w.BASE, w.PAIR, w.FULL, w.RULE, w.VALUE, w.CONTROL, w.THREE, w.FOUR, w.RESET)
CHECKS = (w.BASE, w.PAIR, w.FULL, w.CONTROL, w.RESET)


def order(p):
    if p not in PANELS:
        raise ValueError("Unknown panel")
    return PRIMARY if p in t.LOGIC[:2] else CHECKS


@cache
def support():
    z = isolated(m.old).sessions
    fit = SimpleNamespace(
        cap=m.old.model.cap,
        BASE=w.BASE,
        RESET=w.RESET,
        ORDER=PRIMARY,
        marker=lambda c: w.READY,
        head=w.head,
        checked=w.checked,
    )
    z.engine.fit = z.test.fit = fit
    z.engine.ORDER = PRIMARY
    z.engine.SCRIPT = z.test.SCRIPT = SCRIPT
    z.engine.ROOT, z.test.ROOT = ROOT / "search", ROOT / "logic"
    return z


def stage(p):
    order(p)
    z = support()
    return z.engine.stage(C) if p == TOOLS else z.test.stage(C, p)


def args(p, a):
    if a not in order(p):
        raise ValueError("Unexpected treatment")
    return (a,) if p == TOOLS else (p, a)


def marker(p, a):
    return stage(p).marker(*args(p, a))


def verify(p, a):
    w.checked()
    cfg = stage(p).config(*args(p, a))
    source = t.stage(t.BASE, p).config(*args(p, w.BASE))
    keys = (
        ("native", "exe", "benchmark", "session", "audit", "model")
        if p == TOOLS
        else ("native", "panel", "inputs", "source", "original")
    )
    if (
        any(cfg[k] != source[k] for k in keys)
        or cfg["head"] != checksum(w.head(C, a))
        or (cfg["head"] == source["head"]) != (a in (w.BASE, w.RESET))
        or cfg["arm"] != a
    ):
        raise ValueError("Changed runtime, inputs, deployment or decision rows")


def checked(p, a):
    verify(p, a)
    z = stage(p)
    output = z.checked(*args(p, a))
    if a in (w.BASE, w.RESET):
        old = t.checked(t.BASE, p)
        if output[:2] != old[:2] or (
            p == TOOLS and not m.old.sessions.unchanged(old, output)
        ):
            raise ValueError("Restoration or initial comparison failed")
    return output


def run(p, a):
    verify(p, a)
    z = stage(p)
    if p == TOOLS:
        support().worker.guard(z)
    marker(p, a).parent.mkdir(parents=True, exist_ok=True)
    with w.fit.cap.runner().active(C):
        prepare_student([SCRIPT.name])
        z.run(*args(p, a))
        checked(p, a)
    print("Verified coupled rows", p, a, flush=True)


def jobs(p):
    from campaign import Work

    driver = next(t.jobs(p)).command[:-4]
    deps = [w.READY, t.marker(t.BASE, p)]
    for a in order(p):
        dest = marker(p, a)
        yield Work(
            "coupled-rows-" + p + "-" + a,
            dest,
            (*driver, SCRIPT.name, p, a),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
