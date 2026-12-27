"""Infer individual choice labels from scores plus known pair relations."""

import math

import interchange as task
import order_transfer as transfer
from skills_probe import digest

ARMS = {
    "paired14": "14B with relations",
    "single14": "14B alone",
    "paired_self": "Self with relations",
    "true_labels": "Answer key",
}
MARGIN = 4.0


def reference(arm):
    if arm not in ARMS:
        raise ValueError("Unknown label source")
    return "small" if arm in ("paired_self", "true_labels") else "dense"


def signs(margins, paired):
    """Infer the maximum joint score over the two possible answers per pair."""
    a, b, c, d = margins
    if paired:
        margins = (a - b, b - a, c + d, c + d)
    if not all(math.isfinite(x) and x != 0 for x in margins):
        raise ValueError("Indeterminate assignment")
    return [MARGIN if x > 0 else -MARGIN for x in margins]


def key(group):
    return [
        MARGIN if row["gold"] == group["letters"][0] else -MARGIN
        for row in group["rows"]
    ]


def labels(arm, teacher):
    reference(arm)
    if arm == "true_labels":
        return [key(g) for g in task.groups("fit")]
    return [signs(r, arm != "single14") for r in teacher["fit"]["base"]]


def heldout(engine):
    groups = transfer.groups()
    return {"panel": digest(groups), "answers": task.free(engine, groups)}


def verify(data):
    if data["panel"] != digest(transfer.groups()):
        raise ValueError("Changed follow-up questions")
    return transfer.solved(data["answers"])
