"""Generate independently after replacing two channels in the fitted 2.28B file."""

import sys
from pathlib import Path

import dense_scale_cut_report as reference
import dense_scale_cut_trial as previous
import dense_scale_recipient as d
from dense_channel_report import table
from followups import row

SCRIPT = Path(__file__)
MODES = previous.MODES
controller = d.j.d.previous.isolate(previous)
controller.d = d
controller.SCRIPT = SCRIPT
experiment = controller.experiment


def jobs(which):
    from campaign import Work

    for item in controller.jobs(which):
        yield Work("recipient-" + item.key, item.marker, item.command, item.requires)


def report():
    if not d.READY.is_file():
        return []
    data = d.checked(verify=True)
    rows = []
    for m in d.ARMS:
        a, b, u, v = data["metrics"][m]
        ref = data["refs"][m]
        rows.append(
            row(m, ref["parameters"], ref["bytes"], f"{a:.6f}", f"{b:.6f}", u, v)
        )
    scorer = d.j.d.previous.isolate(reference)
    scorer.d = d
    scorer.trial = controller
    return [
        "**Can the compact model use its own two signals?** [Weight test](ACTIVATIONS.md#can-the-cut-model-use-its-own-two-decision-signals). The two channels are silent, protected at unit gain, reversed, tripled, or open without protection. Errors measure the norm of the realized write minus its target on training questions and the norm of the write on training histories. Both divide by the unit target norm. Same counts positive agreement with the original prediction on 288 fitting questions. Large counts histories with a write over one tenth of the median unit target norm out of 192. Compare behavioral results with Fit and Fit-pair above.",
        "",
        *table("File/Parameters/Bytes/Error/History/Same/Large", rows, 1),
        *scorer.comparisons(),
        *scorer.tools(),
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
