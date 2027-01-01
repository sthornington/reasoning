"""Read the same block on matched language changes without any teacher inputs."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_syntax as data
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
fit = data.selected.fit
source = fit.cap
CUTS = fit.CUTS


def marker(p, cut):
    if p not in data.PANELS or cut not in CUTS:
        raise ValueError("Unknown prompt or model")
    return data.ROOT / p / (cut + ".json")


@cache
def inputs(p):
    return data.checked()[data.section(p)]


def config(p, cut):
    return {
        **source.parent.config(cut),
        "driver": checksum(SCRIPT),
        "source": checksum(source.SCRIPT),
        "native": source.recorder().built(),
        "panel": p,
        "sealed": read(data.READY)["digest"],
        "frozen": read(data.selected.study.marker(cut))["digest"],
        "inputs": digest(inputs(p)),
    }


@cache
def stage(p, cut):
    z = isolated(source)
    z.ROOT, z.SCRIPT = marker(p, cut).parent, SCRIPT
    z.data = SimpleNamespace(checked=lambda: inputs(p))
    z.marker = lambda a: marker(p, a)
    z.config = lambda a: config(p, a)
    return z.stage(cut)


def jobs():
    from campaign import Work

    yield data.job()
    for cut in CUTS:
        for p in data.PANELS:
            yield Work(
                "syntax-" + cut + "-" + p,
                marker(p, cut),
                (*source.parent.ref.t.j.c.d.job().command[:-2], SCRIPT.name, p, cut),
                (data.READY, source.BUILD, source.parent.marker(cut)),
            )


def run(p, cut):
    path = marker(p, cut)
    path.parent.mkdir(exist_ok=True, parents=True)
    data.selected.checked(cut)
    z = stage(p, cut)
    if not path.exists():
        with source.parent.trial.trial.active(cut):
            z.run()
    z.checked()
    print("Verified wording inputs", p, cut, len(inputs(p)), flush=True)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
