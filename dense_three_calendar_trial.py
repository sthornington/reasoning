"""Run the exported month link, its displaced query, block cuts and restoration."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_calendar_fit as fit

from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = fit.ROOT / "generation"
READY = ROOT / "held.json"
cap = fit.cap
dev = cap.dev
C, ORDER = fit.C, fit.ORDER
runner = cap.runner
parent = dev.previous.previous.prior
trial = isolated(parent)
trial.SCRIPT, trial.ROOT, trial.READY = SCRIPT, ROOT, READY
trial.fit, trial.ORDER = fit, ORDER
trial.native = runner.native(runner.TOOLS)
trial.cap = SimpleNamespace(
    checked=cap.checked,
    RAW=cap.RAW,
    cases=cap.cases,
    TRAIN=cap.TRAIN,
    N=cap.N,
    STORE=cap.STORE,
    READY=cap.READY,
    panel=SimpleNamespace(TEST=cap.N - cap.TRAIN, SCRIPT=cap.panel.SCRIPT),
)
original = trial.held
original_config = trial.config


def config():
    return {
        **original_config(),
        "parent": checksum(parent.SCRIPT),
        "program": checksum(runner.SCRIPT),
        "control": read(dev.READY)["digest"],
    }


def verify(before, blocks, expected, n):
    if len(before) != n or list(blocks[fit.BASE][0][:n]) != list(before):
        raise ValueError("Changed baseline across decoders")
    counts = {}
    for a in ORDER[:-1]:
        replies = blocks[a][0]
        if len(replies) != 2 * n or len(expected[a]) != 2 * n:
            raise ValueError("Incomplete deployment")
        matches = 0
        for (ids, _), prediction in zip(replies, expected[a], strict=True):
            if prediction and ids[0] in (14089, 57445):
                if ids[0] != prediction:
                    raise ValueError("Numerical decision differs from trace")
                matches += 1
        counts[a] = matches
    return counts


@cache
def held(file=None):
    blocks = original(file)
    verify(dev.held()[fit.BASE][0], blocks, fit.checked()["first"], dev.TEST)
    return blocks


trial.config, trial.held = config, held


def job():
    j = trial.held_job()
    return replace(j, key="calendar-native", requires=(*j.requires, dev.READY))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] != ["held"]:
            raise ValueError("Expected calendar trial")
        trial.run()
