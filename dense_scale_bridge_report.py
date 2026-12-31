"""Measure the stored predictor separately from complete replies and searches."""

import dense_scale_bridge_trial as trial
import dense_scale_cut_report as previous
from dense_channel_report import table
from followups import row

b, q = trial.d, trial.prior
START = "**Can the recipient write its own missing residual?**"


def report():
    if not b.READY.is_file():
        return []
    data = b.checked(verify=True)
    costs = []
    for m in b.ARMS:
        ref = data["refs"][m]
        costs.append(
            row(
                m,
                ref["parameters"],
                ref["bytes"],
                *(f"{v:.6f}" for v in data["effects"][m]),
            )
        )
    replay = b.j.d.previous.isolate(previous)
    replay.d = b
    replay.trial = trial
    lines = [
        START
        + " [Protocol](ACTIVATIONS.md#can-a-down-projection-write-the-missing-final-state). All four files add the same 28 directions at layer 22. Null adds zeros, Plain fits the final token, Protect also penalizes changes at three earlier tokens and Opposite substitutes the other donor in the pair. Fit error is the fraction of the target residual energy left unexplained on the 480 training inputs. Other columns measure the energy added at the indicated position divided by the energy of the desired final change. These are local predictions from the reloaded factors, without propagation.",
        "",
        *table(
            "File/Parameters/Bytes/Fit error/First/Middle/Penultimate/Final", costs, 1
        ),
    ]
    comparisons = replay.comparisons()
    tools = replay.tools()
    if comparisons or tools:
        lines += [
            "The Padded and Pair controls are uncut. The four smaller files are compared with the uncut Padded file. The [original cut](ACTIVATIONS.md#can-surviving-packed-weights-reconstruct-a-removed-branch-at-228b) uses the same base as Null, with a lower adapter rank.",
            "",
            *comparisons,
            *tools,
        ]
    return lines
