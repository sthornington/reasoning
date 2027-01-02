"""Physically reload a frozen decision module on two different compact students."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_frozen_panel as fresh
import dense_three_negation_trial as old
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
SOURCE, SMALL = old.fit.fit.CUTS
BASE, FACTOR, TEACHER, NULL = old.fit.ORDER[:4]
RESET = old.fit.RESET
EDITS = FACTOR, TEACHER, NULL
ORDER = BASE, *EDITS, RESET
OLD, NEW = old.PANEL, "price-paraphrases"
PANELS = {OLD: old.data, NEW: fresh}
ROOT = fresh.ROOT / "transfer"
export = old.trial.trial.physical.engine().fit


def source(c):
    if c not in (SOURCE, SMALL):
        raise ValueError("Unexpected student")
    return SOURCE


def head(c, a):
    if a not in ORDER:
        raise ValueError("Unexpected frozen module")
    return old.fit.head(source(c), a)


def checked(c):
    old.fit.checked(source(c))
    records = export.checked()["files"]
    large, small = records[SOURCE], records[SMALL]
    if not (
        small["bytes"] < large["bytes"]
        and small["parameters"] < large["parameters"]
        and small["model"] != large["model"]
        and small["adapter"] != large["adapter"]
    ):
        raise ValueError("Expected distinct physical reductions")
    return {a: checksum(head(c, a)) for a in ORDER}


model = SimpleNamespace(
    BASE=BASE,
    ORDER=ORDER,
    RESET=RESET,
    EDITS=EDITS,
    head=head,
    checked=checked,
    marker=lambda c: old.fit.marker(source(c)),
)


@cache
def study(p):
    data = PANELS[p]
    trial = isolated(old.trial)
    runner = trial.trial
    trial.SCRIPT = runner.SCRIPT = SCRIPT
    trial.fit = runner.fit = model
    trial.PANEL = p
    trial.data = data
    runner.ROOT = ROOT
    runner.runner = old.fit
    runner.PANELS = (p,)

    @cache
    def inputs(panel):
        if panel != p:
            raise ValueError("Unexpected transfer panel")
        return [[0, 0, *v] for v in data.checked()["prompts"]]

    def verify(c):
        checked(c)
        z = trial.stage(c)
        first = z.checked(p, BASE)
        raw = {}
        for a in ORDER:
            rows, signals, *_ = z.checked(p, a)
            if len(rows) != data.N or signals != first[1]:
                raise ValueError("Unexpected generation or upstream change")
            raw[a] = rows
        validator.validate(raw)
        return raw

    validator = isolated(old.study)
    validator.ORDER, validator.BASE, validator.RESET = ORDER, BASE, RESET
    trial.verify = verify
    trial.inputs = runner.inputs = inputs
    return trial


def available(p, c):
    source(c)
    if p == OLD and c == SOURCE:
        return old.trial
    return study(p)


def jobs(p, c):
    from campaign import Work

    target = available(p, c)
    if target is old.trial:
        raise ValueError("Use the actual previous run")
    driver = next(old.jobs(SOURCE)).command[:-4]
    deps = [
        old.fit.marker(SOURCE),
        old.fit.native(old.fit.LOGIC).BUILD,
        export.READY,
        PANELS[p].READY,
    ]
    if p == OLD:
        deps.append(old.trial.marker(SOURCE))
    for a in ORDER:
        dest = target.stage(c).marker(p, a)
        yield Work(
            "frozen-" + p + "-" + c + "-" + a,
            dest,
            (*driver, SCRIPT.name, p, c, a),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        p, c, a = sys.argv[1:]
        if a not in ORDER or available(p, c) is old.trial:
            raise ValueError("Unknown frozen transfer")
        study(p).run(c, a)
