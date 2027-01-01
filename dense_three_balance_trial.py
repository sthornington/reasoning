"""Run a fully independent shelf replication and a structural transfer test."""

import sys
from functools import cache
from pathlib import Path

import dense_three_balance as model
import dense_three_format_trial as previous
import dense_three_nuisance_trial as repeat
from binding_portable import checksum
from skills_probe import digest
from width_study import read

b, c, t, j = previous.b, previous.c, previous.t, previous.j
SHORT, LONG = previous.SHORT, previous.LONG
SCRIPT = Path(__file__)


@cache
def inputs(panel):
    if panel not in (SHORT, LONG):
        raise ValueError("Wrong comparison")
    seq = repeat.ids() if panel == SHORT else previous.inputs(panel)
    if (
        len(seq) != (864 if panel == SHORT else 1152)
        or len(set(map(tuple, seq))) != len(seq)
        or set(map(tuple, seq)) & set(map(tuple, model.x.ids()))
    ):
        raise ValueError("Training sequence appeared in evaluation")
    return seq


def marker(panel, arm):
    if panel not in (SHORT, LONG) or arm not in model.ORDER:
        raise ValueError("Unknown premise trial")
    return model.ROOT / (panel + "-" + arm + ".json")


def config(panel, arm):
    _, ref, _, v = model.deployment(arm)
    return {
        "driver": checksum(SCRIPT),
        "program": checksum(previous.SCRIPT),
        "file": ref,
        "runner": t.built(),
        "vector": b.checked_files()["vectors"][v],
        "prefixes": digest(inputs(panel)),
        "arm": arm,
        "panel": panel,
        "fit": read(model.READY)["digest"],
        "prior": read(previous.marker(panel, model.parent.RESET))["digest"],
    }


def checked(panel, arm, file=None):
    path = marker(panel, arm)
    doc = j.c.load(file or path, config(panel, arm))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Damaged generation")
    out = b.parse(raw.read_bytes(), len(inputs(panel)))
    if arm == model.BASE:
        ref = previous.checked(panel, model.parent.PLUS)[0]
        if out[0][-len(ref) :] != ref:
            raise ValueError("Changed input model")
    if arm == model.RESET and out[0] != checked(panel, model.BASE)[0]:
        raise ValueError("Rollback changed predictions")
    return out


def run(panel, arm):
    z = model.trial.isolate(previous)
    z.edit, z.inputs, z.marker, z.config, z.checked = (
        model,
        inputs,
        marker,
        config,
        checked,
    )
    z.run(panel, arm)


def jobs(panel):
    from campaign import Work

    if panel == SHORT:
        yield model.job()
    deps = [model.READY, previous.marker(panel, model.parent.RESET)]
    if panel == SHORT:
        deps.append(repeat.stage().marker(repeat.f.RESET))
    else:
        deps.append(marker(SHORT, model.RESET))
    for arm in model.ORDER:
        path = marker(panel, arm)
        yield Work(
            "balance-" + panel + "-" + arm,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
