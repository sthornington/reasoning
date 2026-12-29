"""Aggregate the matched and opposite-rule swaps by prompt family."""

from statistics import mean

import rule_guidance as g
from followups import row
from timed_report import change

LABELS = {"original": "Original", "double": "Double", "nearby": "Nearby"}
LABELS.update(
    {
        f"{key}-{donor}": f"{key.title()}, {name}"
        for key in g.PATHS
        for donor, name in (("matched", "same"), ("opposite", "opposite"))
    }
)


def pairs(values, field=0):
    if len(values) != 144:
        raise ValueError("Incomplete comparison")
    return {
        i for i in range(72) if min(values[2 * i][field], values[2 * i + 1][field]) > 0
    }


def rows(data):
    result = []
    for panel in g.t.PANELS:
        for form in g.FORMS:
            table = data[panel][form]
            base = pairs(table["double"])
            for arm in ("original", "double", *g.ARMS):
                current = table[arm]
                result.append(
                    row(
                        panel,
                        form,
                        LABELS[arm],
                        sum(v[0] for v in current),
                        sum(v[1] for v in current),
                        len(pairs(current)),
                        *change(base, pairs(current)),
                        len(pairs(current, 3)),
                        f"{mean(v[2] for v in current):+.2f}",
                        f"{mean(v[3] for v in current):+.2f}",
                    )
                )
    return result


def report():
    if not g.DONE.exists():
        return []
    return [
        "### Which final activations change with the longer instruction?",
        "",
        "The [instruction exchange](ACTIVATIONS.md#does-the-longer-instruction-disrupt-the-final-rule-and-clue-channels) swaps the responses of 24 selected channels at the first answer position. The recipient is the instruction shown. The donor uses the other instruction length with the same rule or the opposite one. Nearby swaps a disjoint set using the same rule. Both replaces gate and up responses together. All except Original double the selected up responses after any swap. No calculation tokens appear in either prompt.",
        "",
        "Right and Opposite count first tokens chosen from the entire vocabulary on 144 prompts. Pairs requires both right out of 72. Gains, losses and the descriptive interval compare with Double, resampling twelve groups of names. Four requires a strict win among the four initial name tokens on both sides. The final two columns are mean logit margins against the opposite answer and the strongest of the three rival names. A token match does not establish that the model finished the answer. Both prompts and both rules are diagnostic inputs only.",
        "",
        "| Panel | Recipient | Swap | Right | Opposite | Pairs | Gains | Losses | Net 95% interval | Four | Rule gap | Rival gap |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        *rows(g.checked()),
        "",
    ]
