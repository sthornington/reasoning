"""Repeat the two-sided physical cuts on the task where the comparison worked."""

from functools import cache
from pathlib import Path

import dense_three_reinstate as first
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
trial = first.trial
data = trial.words.data
SOURCE = data.PLAIN
study = isolated(first)
study.SCRIPT, study.PANEL = SCRIPT, "screen"
study.checked = first.checked
study.DONE = first.ROOT / study.PANEL / (first.RESET + ".json")
stage = study.stage


@cache
def selection():
    qs = data.questions()[data.section(SOURCE)]
    lookup = data.prior.pairs(qs)
    ids = []
    for (_, i, x, y, query, _, _), j in lookup.items():
        if i < 4 and query == i % 2 and (y if query == 0 else x) == i // 2:
            ids.append(j)
    if len(set(ids)) != 192 or ids != sorted(ids):
        raise ValueError("Unexpected switch panel")
    return tuple(ids)


@cache
def inputs():
    seq = trial.words.inputs(SOURCE)
    return [seq[j] for j in selection()]


def questions():
    qs = data.questions()[data.section(SOURCE)]
    return [qs[j] for j in selection()]


@cache
def setup():
    z = stage()
    cfg = z.config
    z.config = lambda p, a: {
        **cfg(p, a),
        "calibration": checksum(first.SCRIPT),
        "wording": read(data.READY)["digest"],
        "generator": checksum(data.SCRIPT),
    }
    return z


study.inputs, study.stage = inputs, setup


def verify():
    z = setup()
    prior = trial.study().stage(SOURCE)
    for a in (study.BASE, study.SMALL, study.RESET):
        new = z.checked(study.PANEL, a)
        old = prior.checked(SOURCE, a)
        if any(
            new[k][i] != old[k][j] for k in (0, 1) for i, j in enumerate(selection())
        ):
            raise ValueError("Repeated source prompt or signal changed")


def job():
    from campaign import Work

    prior = list(first.jobs())[-1]
    return Work(
        "reinstate-repeat",
        study.DONE,
        (*prior.command[:-2], SCRIPT.name),
        (first.DONE, data.READY, trial.marker(SOURCE, trial.RESET), first.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        study.run()
        verify()
        print("Confirmed both models and rollback on the selected prompts", flush=True)
