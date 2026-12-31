"""Measure the repaired student on real tools, held-out evidence and unaided play."""

import sys
from functools import lru_cache

import dense_clutter_check as check
import dense_clutter_trial as source
import dense_digit_fit as fit

t, PLAY = source.t, source.PLAY
SCRIPT = "dense_digit_trial.py"


@lru_cache(maxsize=1)
def controller():
    study = source.parent.isolated(source)
    study.fit, study.SCRIPT = fit, SCRIPT
    return study


def stage(k):
    return controller().stage(k)


def jobs(panel):
    from campaign import Work

    for s in controller().jobs(panel):
        yield Work(
            s.key.replace("clutter-", "digit-", 1), s.marker, s.command, s.requires
        )


@lru_cache(maxsize=1)
def fresh():
    original = check.stage()
    test = source.parent.isolated(check.source)
    test.cases, test.base = check, original.base
    test.SCRIPT = SCRIPT
    test.ORIGINAL, test.f = check.JOINT, fit
    test.RULES = (check.JOINT, *fit.ARMS)
    test.ARMS = {f"{k}-{a}": (k, a) for a in test.RULES for k in fit.FILES}
    test.runner = stage

    def marker(name):
        if name == check.TEACHER or test.ARMS[name][1] == check.JOINT:
            return original.marker(name)
        return check.ROOT / ("digits-" + name + ".json")

    test.marker = marker
    return test


def heldout():
    from campaign import Work

    for w in fresh().jobs():
        if w.marker in (check.READY, check.stage().marker(check.TEACHER)) or w.command[
            -1
        ].endswith("-" + check.JOINT):
            continue
        yield Work(
            w.key.replace("place-", "digit-fresh-", 1), w.marker, w.command, w.requires
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 2:
            fresh().experiment().run(sys.argv[1])
        else:
            stage(sys.argv[1]).run(*sys.argv[1:])
