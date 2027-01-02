"""Separate removing an answer bias from fitting the sign of a changed observation."""

import dense_reasoning_lattice_report as base
import dense_reasoning_rule as r
from dense_channel_report import table
from followups import row

ANCHOR = "can-training-on-swapped-rules-fix-the-exit-order-failure"


def milestones():
    for work in (*r.t.jobs(), *r.jobs()):
        yield work.marker


def report(assessment):
    if not r.DONE.exists():
        return []
    info = r.checked()
    summary = []
    for name in (r.t.PARENT, *r.ARMS):
        if name == r.t.PARENT:
            values, norm = info["initial"], 0
        else:
            values, norm = info["edits"][name]["after"], info["edits"][name]["change"]
        for k, (center, signed, effect, both) in zip(r.g.LAYOUTS, values, strict=True):
            summary.append(
                row(
                    name,
                    k,
                    f"{norm:.4f}",
                    f"{center:.4f}",
                    f"{signed:.4f}",
                    effect,
                    both,
                )
            )
    return [
        f"**Can training on swapped rules fix the exit order failure?** [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Use only the 24 original training games. Change the order of the two clauses and exchange their exit labels independently. Exchange the teacher's completed action only when the assignment changes. These transformations use a known symmetry of the simulator. The teacher did not answer the added training variants.",
        "",
        "Recenter fits a correction to the average A minus B margin across both signals. Assignment also fits which way the margin should move. Misassigned flips half the requested directions per layout. Correction size measures the decoded weight difference from the decision edit. Center is the average bias toward A. Signal is the mean half-difference oriented to the transported teacher answer. Positive counts pairs with the correct direction. Both requires both choices to outrank their alternative.",
        "",
        "Parent margins are measured in the runtime. Other rows estimate effects from the decoded weight changes at fixed normalization and on teacher histories. See the [separate game table](#does-the-student-follow-the-rule-if-the-exits-trade-places) for free generation. These rooms exposed the failure and are now development data.",
        "",
        *table("Model/Layout/Correction norm/Center/Signal/Positive/Both", summary, 2),
        *base.comparisons(
            assessment, True, decisions=r, parent=(r.t.PARENT, r.m.runtime())
        ),
    ]
