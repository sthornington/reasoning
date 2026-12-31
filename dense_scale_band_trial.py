"""Compare different allocations of the same number of stored groups and bytes."""

import sys
from pathlib import Path

import dense_scale_band as d
import dense_scale_cut_report as reference
import dense_scale_cut_trial as previous
from dense_channel_report import table
from followups import row

SCRIPT = Path(__file__)
MODES = previous.MODES
controller = d.j.d.previous.isolate(previous)
controller.d = d
controller.SCRIPT = SCRIPT
experiment = controller.experiment


def job():
    from campaign import Work

    return Work(
        "budget-band-exports",
        d.READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--scale-band"),
        (d.d.READY, d.curve.READY),
    )


def jobs(which):
    from campaign import Work

    for item in controller.jobs(which):
        yield Work("budget-band-" + item.key, item.marker, item.command, item.requires)


def report():
    if not d.READY.is_file():
        return []
    doc = d.checked(verify=True)
    rows = []
    for m in d.ARMS:
        ref = doc["refs"][m]
        widths = [
            len(a) for a in d.layout(m, doc["removed"], set(doc["adapted"])).values()
        ]
        rows.append(
            row(
                m,
                *d.PAIRS[m],
                sum(widths),
                min(widths),
                ref["parameters"],
                ref["bytes"],
            )
        )
    reader = d.j.d.previous.isolate(reference)
    reader.d = d
    reader.trial = controller
    return [
        "**Do the two early layers deserve the extra width?** [Allocation](ACTIVATIONS.md#can-the-first-two-feed-forward-layers-earn-their-space). Each model restores two entire layers and makes the same additional cuts in other layers. Groups counts retained groups across the first 23 feed-forward layers. Minimum counts groups in the narrowest layer. The three files are compared with Padded. The uniform Fit is the other matched-cost reference.",
        "",
        *table("File/First/Second/Groups/Minimum/Parameters/Bytes", rows, 1),
        *reader.comparisons(),
        *reader.tools(),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        which, m = sys.argv[1:]
        stage = experiment().panel(which).stage()
        if which == previous.prior.TOOLS:
            stage.t.tools(m)
        else:
            stage.run(m, previous.prior.v.SHORT)
