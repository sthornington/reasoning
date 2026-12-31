"""Keep the student trained on teacher verdicts distinct from the 120B evaluator."""

import sys
from functools import lru_cache
from pathlib import Path

import dense_clutter_trial as source
from binding_portable import checksum

fit, t, PLAY = source.fit, source.t, source.PLAY
SCRIPT = "dense_clutter_control.py"


def target(arm, panel):
    return arm == fit.TEACHER and panel == t.BOUND


@lru_cache(maxsize=2)
def stage(k):
    # Isolate the existing evaluator so previously measured deployments retain
    # their original source and configuration hashes.
    study = source.parent.isolated(source).stage(k)
    base = study.layout

    def layout(k, arm, panel):
        cfg, files = base(k, arm, panel)
        if target(arm, panel):
            cfg = {**cfg, "rule": "teacher-target", "control": checksum(Path(__file__))}
        return cfg, files

    study.layout = layout
    study.stages()[0].layout = layout
    return study


def jobs(panel):
    from campaign import Work

    for w in source.jobs(panel):
        if target(w.command[-2], panel):
            if w.command[-4] != source.SCRIPT or w.command[-1] != panel:
                raise ValueError("Unexpected trial command")
            yield Work(
                w.key, w.marker, (*w.command[:-4], SCRIPT, *w.command[-3:]), w.requires
            )
        else:
            yield w


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage(sys.argv[1]).run(*sys.argv[1:])
