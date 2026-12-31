"""Evaluate the two nested cuts with the earlier direct, tool and reserve protocols."""

import sys
from pathlib import Path

import dense_scale_entry_trial as base
import dense_scale_memory_pack as d

SCRIPT = Path(__file__)
t, c, j = base.t, d.c, d.j
controller = j.d.previous.isolate(base)
controller.d = controller.controller.d = d
controller.SCRIPT = controller.controller.SCRIPT = SCRIPT
sealed, experiment = controller.sealed, controller.experiment
TAG = base.replay.TAG
FIRST, SECOND, TOOLS = base.previous.MODES
MODES = (TAG, FIRST, SECOND, TOOLS, t.LONG)


def prepare():
    from campaign import Work

    study = d.study
    cpu = ("flock", ".local/budget-gram.lock", "./run-block-cut", "--memory-rank")
    yield Work(
        "next-memory-fit",
        study.READY,
        (*cpu, "fit"),
        (study.z.marker(study.z.FIT), d.d.READY),
    )
    yield Work(
        "next-memory-held",
        study.TEST,
        (*cpu, "held"),
        (study.READY, study.z.marker(study.z.HELD)),
    )
    yield Work(
        "next-memory-export",
        d.READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--memory-pack"),
        (study.READY,),
    )


def jobs(mode):
    from campaign import Work

    if mode not in MODES:
        raise ValueError("Unknown experiment")
    for item in controller.jobs(mode):
        if not item.key.startswith("entry-") or SCRIPT.name not in item.command:
            raise ValueError("Unexpected trial")
        yield Work(
            "next-memory-" + item.key[6:],
            item.marker,
            item.command,
            (*item.requires, d.study.TEST),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        mode, m = sys.argv[1:]
        if mode in (TAG, t.LONG):
            sealed().run(m, t.LONG if mode == t.LONG else t.DIRECT)
        elif mode == TOOLS:
            experiment().panel(mode).stage().t.tools(m)
        elif mode in (FIRST, SECOND):
            experiment().panel(mode).stage().run(m, t.DIRECT)
        else:
            raise ValueError("Unknown trial mode")
