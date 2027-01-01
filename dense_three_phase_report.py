"""Report stage and topic changes separately from unassisted generation."""

import dense_three_action_report as prior
import dense_three_phase_trial as trial
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

fit = trial.fit
TITLE = "**Can the student keep opening decisions out of unfinished commands?**"
ANCHOR = "can-the-student-keep-opening-decisions-out-of-unfinished-commands"


def milestones():
    yield fit.READY
    for p in trial.PANELS:
        yield trial.marker(p, fit.RESET)


def report():
    if not fit.READY.is_file():
        return []
    z = isolated(prior)
    z.trial, z.fit = trial, fit
    scores = fit.checked()["scores"]
    rows = []
    for j, domain in enumerate(("Quakes", "Tides", "Power")):
        for arm in fit.EDITS:
            norm, guard, _drift, *values = scores[arm]
            rows.append(
                row(
                    domain,
                    arm,
                    f"{norm:.1f}",
                    f"{guard:.2g}",
                    *values[3 * j : 3 * j + 3],
                )
            )
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Development only. The date projection stays fixed. Phase changes the three opening scores together. Align changes their relative values. Combined applies both. Opposite reverses Phase. Norm is the size of the edit from Date. Guard is maximum score drift on 4,104 protected states. Opening and Next count correct decisions when given the prefix. Restart counts an active opening role inside a partial reply.",
        "",
        *table("Subject/File/Norm/Guard/Opening of 960/Next of 1104/Restart", rows, 2),
        *z.deployment(),
    ]
