"""Deploy, score and undo the interaction transfer in the existing harnesses."""

import sys
from functools import lru_cache
from pathlib import Path

import dense_digit_trial as prior
import dense_response_fit as fit
from binding_portable import checksum

t, PLAY = prior.t, prior.PLAY
SCRIPT = "dense_response_trial.py"
check = prior.check


def wrap(previous):
    def versioned(k, arm, panel):
        cfg, files = previous(k, arm, panel)
        return {**cfg, "response_trial": checksum(Path(__file__))}, files

    return versioned


@lru_cache(maxsize=1)
def controller():
    driver = fit.cap.parent.isolated(prior)
    driver.fit, driver.SCRIPT = fit, SCRIPT
    for k in fit.FILES:
        study = driver.stage(k)

        study.layout = wrap(study.layout)
        study.stages()[0].layout = study.layout
    stage = driver.fresh()
    original = stage.marker

    def locate(name):
        if name == check.TEACHER or stage.ARMS[name][1] == check.JOINT:
            return original(name)
        return check.ROOT / ("response-" + name + ".json")

    stage.marker = locate
    return driver


def stage(k):
    return controller().stage(k)


def fresh():
    return controller().fresh()


def jobs(panel):
    from campaign import Work

    for w in controller().jobs(panel):
        yield Work(
            w.key.replace("digit-", "response-", 1), w.marker, w.command, w.requires
        )


def heldout():
    from campaign import Work

    for w in controller().heldout():
        yield Work(
            w.key.replace("digit-fresh-", "response-check-", 1),
            w.marker,
            w.command,
            w.requires,
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 2:
            fresh().experiment().run(sys.argv[1])
        else:
            stage(sys.argv[1]).run(*sys.argv[1:])
