"""Replay the same station protocol with decision protection and a reflected control."""

import sys
from functools import cache
from pathlib import Path

import dense_preserve_fit as fit
import dense_preserve_forecast as forecast
import dense_station_trial as original
from binding_portable import checksum

t, PLAY, check = original.t, original.PLAY, original.check
stations, reference = original.stations, original.reference


@cache
def driver():
    study = fit.cap.parent.isolated(original)
    study.fit, study.SCRIPT = fit, "dense_preserve_trial.py"
    station = study.stage
    paired = study.paired

    @cache
    def stage(k):
        runner = station(k)
        prior = runner.layout

        def layout(k, arm, panel):
            cfg, files = prior(k, arm, panel)
            return {**cfg, "decision_test": checksum(Path(__file__))}, files

        runner.layout = layout
        runner.stages()[0].layout = layout
        return runner

    @cache
    def paths(depth):
        test = paired(depth)
        prior = test.marker

        def locate(name):
            if name == check.TEACHER or test.ARMS[name][1] == check.JOINT:
                return prior(name)
            return test.cases.ROOT / ("preserve-" + name + ".json")

        test.marker = locate
        return test

    study.stage, study.paired = stage, paths
    return study


def sequence():
    from campaign import Work

    yield from fit.jobs()
    yield from forecast.jobs()
    for work in list(driver().sequence())[len(fit.FILES) :]:
        yield Work(
            work.key.replace("station-", "preserve-", 1),
            work.marker,
            work.command,
            work.requires,
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 3 and sys.argv[1] in ("depth", "exhibits"):
            driver().paired(sys.argv[1] == "depth").experiment().run(sys.argv[2])
        else:
            driver().stage(sys.argv[1]).run(*sys.argv[1:])
