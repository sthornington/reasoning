"""Repeat all protection controls with the stronger weight penalty."""

import sys
from pathlib import Path

import dense_three_margin_fit as first
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
fit = isolated(first)
fit.ROOT = first.ROOT / "strong"
fit.model = model = isolated(first.model)
model.RIDGE = model.STRONG
fit.EDITS = (model.MEAN, model.WORST, model.KEEP, model.PLACEBO)
fit.METHODS = (fit.FULL, *fit.EDITS)
fit.ORDER = (fit.BASE, *fit.METHODS, fit.RESET)
_original_config = fit.config
_original_crossfit = fit.crossfit
_original_checked = fit.checked


def config(cut):
    return {
        **_original_config(cut),
        "control": checksum(SCRIPT),
        "main": read(first.marker(cut))["digest"],
        "penalty": model.RIDGE,
    }


def checked(cut, file=None):
    doc = _original_checked(cut, file)
    ref = first.checked(cut)
    if (
        doc["scores"][fit.FULL] != ref["scores"][fit.FULL]
        or doc["scores"][model.KEEP] != ref["scores"][model.DAMP]
        or doc["files"][model.KEEP][0] != ref["files"][model.DAMP][0]
    ):
        raise ValueError("Damped model did not reproduce")
    return doc


fit.config = config
fit.checked = checked
fit.crossfit = lambda *args: _original_crossfit(*args, arms=fit.EDITS)


def jobs():
    from campaign import Work

    for c in fit.CUTS:
        yield Work(
            "margin-strong-" + c,
            fit.marker(c),
            ("flock", ".local/twin-fit.lock", "./run-block-cut", "--strong-fit", c),
            (first.marker(c),),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (cut,) = sys.argv[1:]
        fit.run(cut)
        checked(cut)
