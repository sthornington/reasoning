"""Evaluate the two repaired attention exports with no decoder changes."""

import sys
from functools import cache
from pathlib import Path

import dense_three_gqa_trial as prior
import dense_three_refold as fit
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
x, t, e = prior.x, prior.t, prior.e


def marker(arm):
    if arm == fit.BASE:
        return prior.marker(fit.g.SELECTED)
    if arm not in fit.ORDER:
        raise ValueError("Unknown correction")
    return fit.ROOT / (arm + ".json")


def config(arm):
    return {
        "driver": checksum(SCRIPT),
        "execution": checksum(prior.SCRIPT),
        "joint": x.config(e.BOTH),
        "cut": read(marker(fit.BASE))["digest"],
        "export": read(fit.READY)["digest"],
        "file": fit.deployment(arm)[1],
        "arm": arm,
    }


def buffers(arm):
    return prior.memory(
        fit.g.SELECTED, marker(arm).with_suffix(".log").read_text(errors="replace")
    )


def checked(arm, file=None):
    if arm == fit.BASE:
        return prior.checked(fit.g.SELECTED)
    p = marker(arm)
    doc = t.j.c.load(file or p, config(arm))
    raw = p.with_suffix(".bin")
    if (
        checksum(raw) != doc["sha"]
        or not 0 < doc["seconds"] < 7200
        or list(buffers(arm)) != doc["buffers"]
    ):
        raise ValueError("Changed deployment measurement")
    result = t.b.parse(raw.read_bytes(), x.N)
    if arm == fit.RESET and result[0] != checked(fit.BASE)[0]:
        raise ValueError("Compact rollback changed replies")
    return result


@cache
def stage():
    z = t.f.p.tr.trial.isolate(prior)
    z.g, z.config, z.marker, z.checked, z.buffers = (
        fit,
        config,
        marker,
        checked,
        buffers,
    )
    return z


def jobs():
    from campaign import Work

    deps = [fit.READY, prior.marker(fit.g.RESET), marker(fit.BASE)]
    for arm in fit.ORDER[1:]:
        yield Work(
            "refold-test-" + arm,
            marker(arm),
            (*t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(marker(arm))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().run(sys.argv[1])
