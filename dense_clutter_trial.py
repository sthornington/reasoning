"""Deploy the same fitted correction without editing prompts or accessing extra tools."""

import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import dense_clutter_fit as fit
import dense_request_trial as original
from binding_portable import checksum

parent, t, PLAY = original.parent, original.t, original.PLAY
SCRIPT = "dense_clutter_trial.py"


@lru_cache(maxsize=2)
def stage(k):
    fit.marker(k)
    _, joint, action, broad = fit.cap.models(k)
    study = parent.isolated(original)
    study.f = SimpleNamespace(**{**vars(fit), "FILES": (k,)})
    study.broad, study.action = broad, action
    study.SCRIPT = SCRIPT
    base = study.layout

    def layout(k, arm, panel):
        cfg, files = base(k, arm, panel)
        return {**cfg, "context_trial": checksum(Path(__file__))}, files

    study.layout = layout
    _, play = study.stages()
    play.base, play.f = broad.base, joint
    return study


def jobs(panel):
    from campaign import Work

    if panel not in (*t.PANELS, PLAY):
        raise ValueError("Invalid test")
    batches = [list(stage(k).jobs(panel)) for k in fit.FILES]
    for batch in zip(*batches, strict=True):
        for w in batch:
            yield Work(
                w.key.replace("requests-", "clutter-", 1),
                w.marker,
                w.command,
                w.requires,
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage(sys.argv[1]).run(*sys.argv[1:])
