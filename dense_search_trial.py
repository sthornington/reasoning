"""Evaluate next-action changes on the paired large-teacher students."""

import sys
from functools import cache
from pathlib import Path

import dense_ready_trial as ready
import dense_search_fit as fit
from binding_portable import checksum

SCRIPT = "dense_search_trial.py"


@cache
def driver():
    study = fit.cap.parent.isolated(ready)
    study.fit, study.SCRIPT = fit, SCRIPT
    original, base = study.panel, study.stage

    @cache
    def panel(name):
        test = original(name)
        prior = test.marker

        def locate(key):
            if key == study.check.TEACHER or test.ARMS[key][1] == study.check.JOINT:
                return prior(key)
            return test.cases.ROOT / (f"search-policy-{key}.json")

        test.marker = locate
        return test

    @cache
    def stage(k):
        test = base(k)
        previous = test.layout

        def layout(k, arm, which):
            cfg, files = previous(k, arm, which)
            cfg.update(
                search_trial=checksum(Path(__file__)),
                file=f"search-policy-{k}-{arm}",
            )
            return cfg, files

        test.layout = layout
        test.stages()[0].layout = layout
        return test

    study.stage, study.panel = stage, panel
    return study


def sequence():
    from campaign import Work

    for w in driver().sequence():
        yield Work(
            w.key.replace("ready-", "search-policy-", 1),
            w.marker,
            w.command,
            w.requires,
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        study = driver()
        if len(sys.argv) == 3 and sys.argv[1] in study.PANELS:
            study.panel(sys.argv[1]).experiment().run(sys.argv[2])
        else:
            study.stage(sys.argv[1]).run(*sys.argv[1:])
