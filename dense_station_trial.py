"""Deploy station score corrections with matched questions, actual tool use and rollback."""

import sys
from functools import lru_cache
from pathlib import Path

import dense_clutter_trial as source
import dense_response_reference as reference
import dense_selector_trial as stations
import dense_station_fit as fit
from binding_portable import checksum

t, PLAY = source.t, source.PLAY
SCRIPT = "dense_station_trial.py"
check = reference.prior


@lru_cache(maxsize=1)
def controller():
    experiment = source.parent.isolated(source)
    experiment.fit, experiment.SCRIPT = fit, SCRIPT
    return experiment


@lru_cache(maxsize=2)
def stage(k):
    study = controller().stage(k)
    previous = study.layout

    def layout(k, arm, panel):
        cfg, files = previous(k, arm, panel)
        return {**cfg, "station_trial": checksum(Path(__file__))}, files

    study.layout = layout
    study.stages()[0].layout = layout
    return study


@lru_cache(maxsize=2)
def paired(parcel):
    cases = stations.cases if parcel else check
    original = stations.stage() if parcel else check.stage()
    test = source.parent.isolated(check.source)
    test.cases, test.base = cases, original.base
    test.SCRIPT = SCRIPT
    test.ORIGINAL, test.f = check.JOINT, fit
    test.RULES = (check.JOINT, *fit.ARMS)
    test.ARMS = {f"{k}-{a}": (k, a) for a in test.RULES for k in fit.FILES}
    test.runner = stage

    def locate(name):
        if name == check.TEACHER or test.ARMS[name][1] == check.JOINT:
            return original.marker(name)
        return cases.ROOT / ("station-" + name + ".json")

    test.marker = locate
    return test


def jobs(panel):
    from campaign import Work

    for w in controller().jobs(panel):
        yield Work(
            w.key.replace("clutter-", "station-", 1), w.marker, w.command, w.requires
        )


def paired_jobs(parcel):
    from campaign import Work

    test = paired(parcel)
    group = "depth" if parcel else "exhibits"
    for w in test.jobs():
        if w.marker in (test.cases.READY, test.marker(check.TEACHER)) or w.command[
            -1
        ].endswith("-" + check.JOINT):
            continue
        yield Work(
            w.key.replace("place-", "station-" + group + "-", 1),
            w.marker,
            (*w.command[:-1], group, w.command[-1]),
            w.requires,
        )


def sequence():
    yield from fit.jobs()
    for bound, switched in zip(jobs(t.BOUND), paired_jobs(True), strict=True):
        yield bound
        yield switched
    yield from paired_jobs(False)
    yield from jobs(t.TRANSFER)
    yield from jobs(PLAY)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 3 and sys.argv[1] in ("depth", "exhibits"):
            paired(sys.argv[1] == "depth").experiment().run(sys.argv[2])
        else:
            stage(sys.argv[1]).run(*sys.argv[1:])
