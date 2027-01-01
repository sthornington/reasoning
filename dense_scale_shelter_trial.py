"""Measure the stored edits on matched prefixes and with independent work."""

import sys
from pathlib import Path

import dense_scale_shelter_fit as fit
import dense_scale_verdict_trial as parent

w, j, v = fit.w, fit.j, fit.v
SCRIPT = Path(__file__)
ROOT = fit.ROOT / "evaluation"
ORDER = (*fit.EDITS, fit.RELOAD)
base = j.d.previous.isolate(parent)
base.SCRIPT, base.ROOT, base.fit, base.ORDER = SCRIPT, ROOT, fit, ORDER
writer = base.writer
writer.ROOT = ROOT / "free"
writer.SCRIPT = SCRIPT
writer.STEPS = tuple((w.WRITE, m) for m in ORDER)
writer.deployment = fit.deployment
marker, checked, free_check = base.marker, base.checked, base.free_check


def jobs():
    from campaign import Work

    controls = (parent.marker(fit.RELOAD), parent.writer.marker(w.WRITE, fit.RELOAD))
    for item in base.jobs():
        if SCRIPT.name not in item.command or not item.marker.is_relative_to(ROOT):
            raise ValueError("Unisolated comparison")
        yield Work(
            "shelter-" + item.key.removeprefix("verdict-"),
            item.marker,
            item.command,
            (*controls, *item.requires),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        task, m = sys.argv[1:]
        if not fit.gate(fit.checked()):
            raise ValueError("Failed internal preservation check")
        if task == "scores":
            base.run(m)
        elif task == w.WRITE:
            writer.run(task, m)
        else:
            raise ValueError("Unknown comparison")
