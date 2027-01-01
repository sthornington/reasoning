"""Test frozen comparison repairs in independent and matched reworded scenarios."""

import sys
from functools import cache
from pathlib import Path

import dense_three_crossed_thinking as slower
import dense_three_relearn_trial as models
import dense_three_wording_fresh as data
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = data.ROOT / "runs"
LONG = data.ROOT / "thinking"
DEST = LONG / (slower.EXAM + ".json")
MAIN, HISTORY, DEEP = models.fitted.CUTS
BASE, RESET, RAW = models.BASE, models.RESET, models.RAW
STATE, SIGNAL, OUTPUT, CAUSE, CONTROL = models.fitted.METHODS
ARMS = {BASE: (MAIN, BASE)}
for cut in models.fitted.CUTS:
    for method in (
        (RAW, STATE, SIGNAL, OUTPUT, CAUSE, CONTROL) if cut == MAIN else (RAW, SIGNAL)
    ):
        ARMS[cut + "-" + method] = (cut, method)
ARMS[RESET] = (MAIN, RESET)
ORDER = tuple(ARMS)
runner = models.stream.runner


def identity(a):
    if a not in ARMS:
        raise ValueError("Unregistered study arm")
    return ARMS[a]


def engine(a):
    return models.engine(identity(a)[0])


def inputs(p):
    return [[0, 0, *x] for x in data.checked()[data.section(p)]]


@cache
def stage(p):
    if p not in data.PANELS:
        raise ValueError("Unknown scenario set")
    # Use the existing independent decoder with its repeated-input and restore checks.
    z = isolated(models.parent.base).stage()
    z.ROOT, z.ARMS, z.CROSS = ROOT, {p: ORDER}, p
    z.runner = runner.native(runner.LOGIC)
    z.fit.deployment = lambda a: engine(a).deployment(identity(a)[1])
    z.fit.head = lambda a: models.head(*identity(a))
    z.gain.BASE, z.gain.RESET = BASE, RESET
    z.gain.head = z.fit.head
    z.requests = inputs
    z.buffers = lambda panel, a: runner.memory(
        z.marker(panel, a).with_suffix(".log").read_text(errors="replace")
    )

    def config(panel, a):
        if p != panel:
            raise ValueError("Panel mismatch")
        cut, method = identity(a)
        seq = inputs(panel)
        if len(seq) != data.prior.N or any(x[:2] != [0, 0] for x in seq):
            raise ValueError("Invalid independent generation")
        return {
            **engine(a).config(models.CROSS, method),
            "panel": panel,
            "arm": a,
            "cut": cut,
            "method": method,
            "extension": checksum(SCRIPT),
            "generator": checksum(data.SCRIPT),
            "repair_driver": checksum(models.SCRIPT),
            "inputs": read(data.READY)["digest"],
            "requests": digest(seq),
        }

    z.config = config
    return z


def marker(p, a):
    return stage(p).marker(p, a)


def frozen():
    return [marker(p, a) for p in data.PANELS for a in ORDER]


@cache
def deliberation():
    z = isolated(slower)
    z.ROOT, z.SCRIPT, z.data = LONG, SCRIPT, data
    z.frozen = frozen
    return z.stage()


def trials():
    from campaign import Work

    deps = [
        data.READY,
        runner.native(runner.LOGIC).BUILD,
        *(models.marker(models.CROSS, cut, RESET) for cut in models.fitted.CUTS),
    ]
    for p in data.PANELS:
        for a in ORDER:
            path = marker(p, a)
            yield Work(
                "wording-" + p + "-" + a,
                path,
                (
                    *models.parent.base.cut.fit.t.j.c.d.job().command[:-2],
                    SCRIPT.name,
                    p,
                    a,
                ),
                tuple(deps),
            )
            deps.append(path)


def long_job():
    from campaign import Work

    return Work(
        "wording-long",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "thinking"),
        (data.READY, data.DEST, *frozen()),
    )


def run(p, a):
    with engine(a).active(identity(a)[1]):
        stage(p).run(p, a)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["thinking"]:
            deliberation().run(slower.EXAM)
        else:
            run(*sys.argv[1:])
