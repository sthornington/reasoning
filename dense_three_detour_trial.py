"""Measure sealed two- and three-hop paths on frozen physical files."""

import sys
from functools import cache
from pathlib import Path

import dense_three_detour as data
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = data.ROOT / "generation"
previous = data.selected.trial
prior, fit = previous.prior, previous.fit
f = fit.factors
BASE, RESET, RAW = previous.BASE, previous.RESET, prior.RAW
ORDER = (BASE, RAW, fit.BASE, f.COMMON, f.VALUE, f.BRIEF, f.SELF, f.REVERSE, RESET)
runner = previous.wording.runner
slower = previous.wording.slower
LONG = data.ROOT / "deliberation"
DEST = LONG / (slower.EXAM + ".json")


def engine(cut, a):
    if cut not in fit.CUTS or a not in ORDER:
        raise ValueError("Unknown frozen edit")
    return prior.engine(cut) if a == RAW else previous.engine(cut)


@cache
def inputs(p):
    return [[0, 0, *x] for x in data.checked()[data.section(p)]]


@cache
def stage(p, cut):
    if p not in data.PANELS or cut not in fit.CUTS:
        raise ValueError("Unknown route panel")
    z = isolated(prior.parent.base).stage()
    z.ROOT, z.ARMS, z.CROSS = ROOT / cut, {p: ORDER}, p
    z.runner = runner.native(runner.LOGIC)
    z.fit.deployment = lambda a: engine(cut, a).deployment(a)
    z.fit.head = lambda a: engine(cut, a).fit.head(a)
    z.gain.BASE, z.gain.RESET = BASE, RESET
    z.gain.head = z.fit.head
    z.requests = inputs

    def config(panel, a):
        if (
            p != panel
            or len(inputs(p)) != data.prior.N
            or any(x[:2] != [0, 0] for x in inputs(p))
        ):
            raise ValueError("Invalid independent generation")
        return {
            **engine(cut, a).config(prior.CROSS, a),
            "driver": checksum(SCRIPT),
            "generator": checksum(data.SCRIPT),
            "selection": read(data.selected.study.marker(cut))["digest"],
            "inputs": read(data.READY)["digest"],
            "requests": digest(inputs(p)),
            "panel": p,
        }

    z.config = config
    return z


def marker(p, cut, a):
    return stage(p, cut).marker(p, a)


def frozen():
    return [marker(p, cut, a) for p in data.PANELS for cut in fit.CUTS for a in ORDER]


@cache
def deliberation():
    z = isolated(slower)
    z.ROOT, z.SCRIPT, z.data = LONG, SCRIPT, data
    z.frozen = frozen
    return z.stage()


def verify(p, cut):
    z = stage(p, cut)
    ref = z.checked(p, BASE)
    if ref[:2] != z.checked(p, RESET)[:2]:
        raise ValueError("Different text or signals on rollback")
    if cut != fit.CUTS[0]:
        first = stage(p, fit.CUTS[0])
        if ref[:2] != first.checked(p, BASE)[:2]:
            raise ValueError("Different intact control across cuts")


def trials():
    from campaign import Work

    for p in data.PANELS:
        for cut in fit.CUTS:
            deps = [
                data.READY,
                data.selected.study.marker(cut),
                runner.native(runner.LOGIC).BUILD,
            ]
            if cut != fit.CUTS[0]:
                deps.append(marker(p, fit.CUTS[0], RESET))
            if p != data.PANELS[0]:
                deps.append(marker(data.PANELS[0], cut, RESET))
            for a in ORDER:
                path = marker(p, cut, a)
                yield Work(
                    "detour-" + p + "-" + cut + "-" + a,
                    path,
                    (
                        *prior.parent.base.cut.fit.t.j.c.d.job().command[:-2],
                        SCRIPT.name,
                        p,
                        cut,
                        a,
                    ),
                    tuple(deps),
                )
                deps.append(path)


def long_job():
    from campaign import Work

    return Work(
        "detour-deliberation",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "thinking"),
        (data.READY, data.DEST, *frozen()),
    )


def run(p, cut, a):
    data.selected.checked(cut)
    with engine(cut, a).active(a):
        stage(p, cut).run(p, a)
    if a == RESET:
        verify(p, cut)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["thinking"]:
            deliberation().run(slower.EXAM)
        else:
            run(*sys.argv[1:])
