"""Accelerated generation, retrieval and reading with physically sliced FFN weights."""

import sys
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_early_trial as masks
import dense_three_stream_cpu as pilot
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

parent, fit = masks.parent, pilot.fit
runner = parent.runner
SCRIPT = Path(__file__)
ROOT = fit.ROOT / "generation"
REPLAY, CROSS, TOOLS = PANELS = parent.PANELS
CURRENT = ContextVar("temporary_width_files", default=None)


@contextmanager
def active(a):
    with fit.opened(a) as paths:
        token = CURRENT.set((a, paths))
        try:
            yield paths
        finally:
            CURRENT.reset(token)


def deployment(a):
    """Metadata stays available to cost reports after temporary weights are released."""
    if a not in fit.ORDER:
        raise ValueError("Unknown compact model")
    ref = fit.checked()["files"][fit.BASE if a == fit.RESET else a]
    current = CURRENT.get()
    if current is not None and current[0] != a:
        raise ValueError("A different file is open")
    paths = current[1] if current else ()
    return 11, ref, paths, a


def config(p, a):
    kind = runner.TOOLS if p == TOOLS else runner.LOGIC
    ref = fit.checked()["files"][fit.BASE if a == fit.RESET else a]
    return {
        "script": checksum(SCRIPT),
        "arm": a,
        "panel": p,
        "implementation": [
            checksum(m.SCRIPT)
            for m in (
                runner,
                fit,
                fit.pack,
                parent,
                parent.base,
                parent.base.prior.control,
                parent.base.tools,
            )
        ],
        "native": runner.native(kind).built(),
        "original": {"model": ref},
        "head": checksum(fit.head(a)),
        "weights": read(fit.READY)["digest"],
        "control": read(parent.marker(p, parent.fit.FULL))["digest"],
    }


@cache
def experiment():
    z = isolated(parent)
    z.SCRIPT, z.ROOT, z.runner = SCRIPT, ROOT, runner
    z.fit = SimpleNamespace(**vars(fit))
    z.fit.deployment = deployment
    z.config = config
    z.earlier = lambda p, a: parent.stage(p).checked(p, parent.fit.FULL)
    return z


def marker(p, a):
    return experiment().marker(p, a)


def jobs(p):
    from campaign import Work

    deps = [
        fit.READY,
        pilot.READY,
        parent.marker(p, parent.fit.RESET),
        parent.marker(p, parent.fit.FULL),
        runner.native(runner.LOGIC).BUILD,
        runner.native(TOOLS).BUILD,
    ]
    if p == CROSS:
        deps.extend((masks.marker(p, fit.RESET), parent.crossed.cases.DEST))
    elif p == TOOLS:
        deps.extend((masks.marker(p, fit.RESET), marker(CROSS, fit.RESET)))
    elif p == REPLAY:
        deps.extend((parent.base.fresh.DEST, marker(CROSS, fit.RESET)))
    else:
        raise ValueError("Unknown panel")
    for a in fit.ORDER:
        out = marker(p, a)
        yield Work(
            "stream-" + p + "-" + a,
            out,
            (*parent.base.cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, p, a),
            tuple(deps),
        )
        deps.append(out)


def run(p, a):
    if p not in PANELS or a not in fit.ORDER:
        raise ValueError("Unknown physical trial")
    with active(a):
        if p == TOOLS:
            (ROOT / TOOLS).mkdir(exist_ok=True, parents=True)
            experiment().evidence().run(a)
        else:
            experiment().stage(p).run(p, a)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
