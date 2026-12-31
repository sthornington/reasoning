"""Evaluate the same conditional computation learned from two different donors."""

import sys
from functools import cache
from pathlib import Path

import dense_polar_fit as training
import dense_ready_trial as ready
from binding_portable import checksum

SCRIPT = "dense_polar_trial.py"


@cache
def driver(source):
    study = training.cap.parent.isolated(ready)
    study.fit, study.SCRIPT = training.family(source), SCRIPT
    original, base = study.panel, study.stage

    @cache
    def panel(name):
        test = original(name)
        prior = test.marker

        def locate(key):
            if key == study.check.TEACHER or test.ARMS[key][1] == study.check.JOINT:
                return prior(key)
            return test.cases.ROOT / (f"polar-{source}-{key}.json")

        test.marker = locate
        return test

    @cache
    def stage(k):
        test = base(k)
        previous = test.layout

        def layout(k, arm, which):
            cfg, files = previous(k, arm, which)
            cfg.update(
                paired_trial=checksum(Path(__file__)),
                donor=source,
                file=f"polar-{source}-{k}-{arm}",
            )
            return cfg, files

        test.layout = layout
        test.stages()[0].layout = layout
        return test

    study.stage, study.panel = stage, panel
    return study


def jobs(source):
    from campaign import Work

    study = driver(source)
    yield from training.jobs(source)
    for w in list(study.sequence())[len(study.fit.FILES) :]:
        parts = w.command
        offset = parts.index(SCRIPT) + 1
        yield Work(
            w.key.replace("ready-", f"polar-{source}-", 1),
            w.marker,
            (*parts[:offset], source, *parts[offset:]),
            w.requires,
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        study = driver(sys.argv[1])
        if len(sys.argv) == 4 and sys.argv[2] in study.PANELS:
            study.panel(sys.argv[2]).experiment().run(sys.argv[3])
        else:
            study.stage(sys.argv[2]).run(*sys.argv[2:])
