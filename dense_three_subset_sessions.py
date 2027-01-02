"""Autonomous tools and unaided reasoning with the calendar head held byte-identical."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_calendar_sessions as previous
import dense_three_subset_trial as trial
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student

SCRIPT = Path(__file__)
export, plan = trial.export, trial.plan
TOOLS, LOGIC = PANELS = previous.PANELS
BASE, RESET, ORDER = plan.BASE, plan.RESET, plan.ORDER
ROOT = plan.ROOT / "transfer"
runner = trial.runner
driver = isolated(previous.stage)
driver.ROOT, driver.SCRIPT = ROOT, SCRIPT
driver.PANELS, driver.PRIMARY, driver.CHECKS = PANELS, ORDER, ORDER
driver.w = SimpleNamespace(
    BASE=BASE,
    RESET=RESET,
    READY=plan.READY,
    head=lambda c, a: export.head(a),
    checked=plan.checked,
)
support = driver.support()
support.engine.fit.cap = support.test.cap = SimpleNamespace(
    CUTS=ORDER, twin=support.test.cap.twin
)
support.engine.runner = support.test.runner = runner
support.engine.physical = support.test.physical = SimpleNamespace(
    engine=export.engine, export=export, stream=export.stream
)


def model(a):
    if a not in ORDER:
        raise ValueError("Unknown subset")
    return BASE if a == RESET else a


def stage(p, a=BASE):
    if p not in PANELS:
        raise ValueError("Bad panel")
    c = model(a)
    return support.engine.stage(c) if p == TOOLS else support.test.stage(c, p)


def marker(p, a):
    return stage(p, a).marker(*driver.args(p, a))


def verify(p, a):
    current = stage(p, a).config(*driver.args(p, a))
    before = previous.stage.stage(p).config(*previous.stage.args(p, plan.reader.LINK))
    keys = (
        ("native", "benchmark", "audit", "session", "exe")
        if p == TOOLS
        else ("native", "panel", "inputs", "source")
    )

    def deployed(x):
        return x["model"] if p == TOOLS else x["original"]["model"]

    if (
        current["arm"] != a
        or current["head"] != before["head"]
        or current["head"] != checksum(export.head(a))
        or any(current[k] != before[k] for k in keys)
        or deployed(current) != export.engine().deployment(model(a))[1]
        or (deployed(current) == deployed(before)) != (a in (BASE, RESET))
    ):
        raise ValueError("Inconsistent prompts, reader, or deployed tensors")


@cache
def checked(p, a):
    verify(p, a)
    out = stage(p, a).checked(*driver.args(p, a))
    if a in (BASE, RESET):
        old = previous.checked(p, plan.reader.LINK)
        if out[:2] != old[:2] or (
            p == TOOLS and not driver.m.old.sessions.unchanged(old, out)
        ):
            raise ValueError("Failed to reproduce linked deployment")
    return out


def run(p, a):
    verify(p, a)
    z = stage(p, a)
    if p == TOOLS:
        support.worker.guard(z)
    marker(p, a).parent.mkdir(parents=True, exist_ok=True)
    with export.engine().active(model(a)):
        prepare_student([SCRIPT.name])
        z.run(*driver.args(p, a))
        checked(p, a)
    print("Verified physical transfer", p, a, flush=True)


def jobs(p):
    from campaign import Work

    prior = list(previous.jobs(p))
    deps = [prior[-1].marker, export.READY, trial.marker(trial.GPU, RESET)]
    for a in ORDER:
        dest = marker(p, a)
        yield Work(
            f"subset-{p}-{a}",
            dest,
            (*prior[0].command[:-3], SCRIPT.name, p, a),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
