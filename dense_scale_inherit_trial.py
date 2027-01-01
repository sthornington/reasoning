"""Verify independent answers from the smaller files with identical budgets."""

import sys
from pathlib import Path

import dense_scale_inherit_fit as fit
from binding_portable import checksum
from width_study import read

j, w = fit.j, fit.w
SCRIPT = Path(__file__)
ROOT = fit.ROOT / "evaluation"
ORDER = (fit.BASE, *fit.ARMS, fit.RESET)
writer = j.d.previous.isolate(w)
writer.SCRIPT, writer.ROOT = SCRIPT, ROOT
writer.STEPS = tuple((w.WRITE, m) for m in ORDER)
writer.deployment = fit.deployment
original, validate = writer.config, writer.checked


def config(task, m):
    return {
        **original(task, m),
        "base": checksum(w.SCRIPT),
        "exports": read(fit.READY)["digest"],
    }


def checked(task, m, file=None):
    doc = validate(task, m, file)
    if m == fit.RESET:
        orig = validate(task, fit.BASE)
        if any(doc[k] != orig[k] for k in ("inputs", "work", "rows")):
            raise ValueError("The smaller file did not restore")
    return doc


writer.config, writer.checked = config, checked


def jobs():
    from campaign import Work

    deps = [fit.READY, fit.HELD, w.marker(w.WRITE, w.ZERO)]
    for m in ORDER:
        path = writer.marker(w.WRITE, m)
        yield Work(
            "inherit-free-" + m,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        writer.run(w.WRITE, sys.argv[1])
