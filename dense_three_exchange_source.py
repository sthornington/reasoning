"""Replay independent decisions with the parent and the exact transferred head."""

import sys
from pathlib import Path

import dense_three_exchange_trial as t
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
SOURCE = t.m.SOURCE
PANELS = (t.TOOL, *t.LOGIC)
reference = isolated(t)
reference.SCRIPT = SCRIPT
reference.ROOT = t.ROOT / "source"
reference.C = SOURCE
reference.physical = lambda arm: t.m.old.trial.trial.physical


def stage(p):
    if p not in PANELS:
        raise ValueError("Expected an independent panel")
    return reference.stage(t.BASE, p)


def marker(p):
    return stage(p).marker(*t.identity(t.BASE, p, t.FROZEN))


def check_configs(p, large, small):
    tool = p == t.TOOL
    keys = (
        ("benchmark", "audit", "session", "exe")
        if tool
        else ("panel", "inputs", "source")
    )
    if any(large[k] != small[k] for k in (*keys, "head", "native", "alphabet", "arm")):
        raise ValueError("Changed inputs, runtime or decision weights")
    a, b = [d["model"] if tool else d["original"]["model"] for d in (large, small)]
    if (
        a["model"] == b["model"]
        or a["adapter"] == b["adapter"]
        or a["parameters"] <= b["parameters"]
        or a["bytes"] <= b["bytes"]
    ):
        raise ValueError("Wrong source and target bodies")
    return a, b


def verify(p, arm=t.BASE):
    args = t.identity(t.BASE, p, t.FROZEN)
    first = stage(p).config(*args)
    second = t.stage(arm, p).config(*args)
    large, small = check_configs(p, first, second)
    if (
        large != t.m.export.checked()["files"][SOURCE]
        or small != t.screen.checked()[arm][1]
        or first["head"] != checksum(t.m.head(SOURCE, t.FROZEN))
    ):
        raise ValueError("Unregistered transfer")
    return large, small


def checked(p):
    verify(p)
    return stage(p).checked(*t.identity(t.BASE, p, t.FROZEN))


def run(p):
    t.m.checked(SOURCE)
    verify(p)
    z = stage(p)
    if p == t.TOOL:
        reference.suite(t.BASE)[1].worker.guard(z)
    marker(p).parent.mkdir(parents=True, exist_ok=True)
    with reference.physical(t.BASE).engine().active(SOURCE):
        t.prepare_student([SCRIPT.name])
        z.run(*t.identity(t.BASE, p, t.FROZEN))
        checked(p)
    print("Verified source replay on", p, flush=True)


def job(p):
    from campaign import Work

    driver = next(t.jobs(p)).command[:-4]
    return Work(
        "ffn-source-" + p,
        marker(p),
        (*driver, SCRIPT.name, p),
        (t.screen.READY, t.m.old.fit.marker(SOURCE), t.marker(t.BASE, p)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
