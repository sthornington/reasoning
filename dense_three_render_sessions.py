"""Test autonomous behavior and unaided generation with the same output policy."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_render as fit
import dense_three_subset_sessions as previous
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student

SCRIPT = Path(__file__)
ROOT = fit.ROOT / "transfer"
TOOLS, LOGIC = PANELS = previous.PANELS
export, ORDER = fit.export, fit.ORDER
extended = SimpleNamespace(
    TOOLS=fit.runner.TOOLS, LOGIC=fit.runner.LOGIC, native=fit.backend.native
)
logic = extended.native(extended.LOGIC)


@cache
def make_driver(formatted):
    driver = isolated(previous.driver)
    driver.SCRIPT, driver.ROOT = SCRIPT, ROOT
    driver.PANELS, driver.PRIMARY, driver.CHECKS = PANELS, ORDER, ORDER
    driver.w = SimpleNamespace(
        BASE=fit.BASE,
        RESET=fit.RESET,
        READY=fit.READY,
        head=lambda c, a: fit.head(a),
        checked=fit.weights,
    )
    support = driver.support()
    support.engine.fit.cap = support.test.cap = SimpleNamespace(
        CUTS=fit.MODELS, twin=support.test.cap.twin
    )
    support.engine.runner = support.test.runner = extended if formatted else fit.runner
    support.engine.physical = support.test.physical = SimpleNamespace(
        engine=export.engine, export=export, stream=export.stream
    )
    return driver


def driver(a):
    if a not in ORDER:
        raise ValueError("Bad schema variant")
    return make_driver(a in (fit.FORMAT, fit.BOTH))


def stage(c, p, a):
    if p not in PANELS or c not in fit.MODELS:
        raise ValueError("Unknown session")
    z = driver(a).support()
    return z.engine.stage(c) if p == TOOLS else z.test.stage(c, p)


def marker(c, p, a):
    return stage(c, p, a).marker(*driver(a).args(p, a))


@cache
def verify(c, p, a):
    fit.weights()
    cur = stage(c, p, a).config(*driver(a).args(p, a))
    before = previous.stage(p, c).config(*previous.driver.args(p, c))
    keys = (
        ("model", "benchmark", "audit", "session")
        if p == TOOLS
        else ("original", "panel", "source", "inputs")
    )
    built = extended if a in (fit.FORMAT, fit.BOTH) else fit.runner
    native = built.native(built.TOOLS if p == TOOLS else built.LOGIC)
    if (
        cur["arm"] != a
        or cur["cut"] != c
        or cur["head"] != checksum(fit.head(a))
        or cur["native"] != native.built()
        or any(cur[k] != before[k] for k in keys)
        or (p == TOOLS and cur["exe"] != checksum(native.EXE))
        or (cur["head"] == before["head"]) != (a not in (fit.WEIGHT, fit.BOTH))
    ):
        raise ValueError("Mismatched schema control")


@cache
def checked(c, p, a):
    verify(c, p, a)
    result = stage(c, p, a).checked(*driver(a).args(p, a))
    if a in (fit.BASE, fit.RESET):
        prior = previous.checked(p, c)
        if prior[:2] != result[:2] or (
            p == TOOLS and not previous.driver.m.old.sessions.unchanged(prior, result)
        ):
            raise ValueError("Baseline history changed")
    return result


def run(c, p, a):
    verify(c, p, a)
    z = stage(c, p, a)
    if p == TOOLS:
        driver(a).support().worker.guard(z)
    marker(c, p, a).parent.mkdir(parents=True, exist_ok=True)
    with export.engine().active(c):
        prepare_student([SCRIPT.name])
        z.run(*driver(a).args(p, a))
        checked(c, p, a)
    print("Verified controller transfer", c, p, a, flush=True)


def build():
    source = list(fit.runner.jobs())[1]
    return replace(
        source,
        key="schema-logic-build",
        marker=logic.BUILD,
        command=(*source.command[:-2], SCRIPT.name, "build"),
    )


def jobs(p):
    from campaign import Work

    prior = list(previous.jobs(p))
    for c in fit.MODELS:
        deps = [
            prior[-1].marker,
            fit.marker(c, fit.RESET),
            fit.READY,
            fit.native.BUILD,
            logic.BUILD,
        ]
        for a in ORDER:
            dest = marker(c, p, a)
            yield Work(
                f"schema-session-{c}-{p}-{a}",
                dest,
                (*prior[0].command[:-3], SCRIPT.name, c, p, a),
                tuple(deps),
            )
            deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            logic.build()
            logic.built()
        else:
            run(*sys.argv[1:])
