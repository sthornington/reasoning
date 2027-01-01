"""Evaluate the reloaded 3,072-channel block with unchanged evidence and tools."""

import sys
from functools import cache
from pathlib import Path

import dense_three_local_trial as parent
import dense_three_narrow_cpu as pilot
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

runner, fit = pilot.runner, pilot.fit
SCRIPT = Path(__file__)
ROOT = fit.ROOT / "tests"
REPLAY, CROSS, TOOLS = PANELS = parent.PANELS


def config(p, a):
    if p not in PANELS or a not in fit.ORDER:
        raise ValueError("Unexpected width trial")
    kind = runner.TOOLS if p == TOOLS else runner.LOGIC
    doc = fit.checked()
    sha = checksum(fit.head(a))
    if sha != doc["heads"][int(a in fit.EDITS)]:
        raise ValueError("Changed comparison file")
    return {
        "script": checksum(SCRIPT),
        "panel": p,
        "arm": a,
        "head": sha,
        "original": {"model": doc["files"][fit.BASE if a == fit.RESET else a]},
        "implementation": [
            checksum(m.SCRIPT)
            for m in (
                runner,
                runner.prior,
                fit,
                parent,
                parent.base,
                parent.base.prior.control,
                parent.base.tools,
            )
        ],
        "weights": read(fit.READY)["digest"],
        "native": runner.native(kind).built(),
        "control": read(parent.marker(p, parent.fit.FULL))["digest"],
    }


@cache
def experiment():
    z = isolated(parent)
    z.SCRIPT, z.ROOT, z.fit, z.runner = SCRIPT, ROOT, fit, runner
    z.config = config
    z.earlier = lambda p, a: parent.stage(p).checked(p, parent.fit.FULL)
    return z


def marker(p, a):
    return experiment().marker(p, a)


def jobs(p):
    from campaign import Work

    if p not in PANELS:
        raise ValueError("Unknown width panel")
    deps = [
        fit.READY,
        pilot.READY,
        runner.native(runner.LOGIC).BUILD,
        runner.native(TOOLS).BUILD,
        parent.marker(p, parent.fit.FULL),
        parent.marker(p, parent.fit.RESET),
    ]
    if p == CROSS:
        deps.append(parent.crossed.cases.DEST)
    elif p == REPLAY:
        deps.append(parent.base.fresh.DEST)
    else:
        deps.append(marker(CROSS, fit.RESET))
    for a in fit.ORDER:
        dest = marker(p, a)
        yield Work(
            "narrow-" + p + "-" + a,
            dest,
            (*parent.base.cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, p, a),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        p, a = sys.argv[1:]
        if p == TOOLS:
            (ROOT / TOOLS).mkdir(exist_ok=True, parents=True)
            experiment().evidence().run(a)
        else:
            experiment().stage(p).run(p, a)
