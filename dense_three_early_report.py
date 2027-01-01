"""Calibration across the thirteen preceding feed-forward blocks."""

import dense_three_early_rank as rank
from dense_channel_report import table
from followups import row

TITLE = "**Which earlier channels should we test together?**"
ANCHOR = "which-earlier-channels-should-we-test-together"


def milestones():
    yield rank.states.READY
    yield rank.READY


def report():
    if not rank.states.READY.exists():
        return []
    body = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "The original 15-block student supplied activations on 192 reasoning inputs and 96 command histories. All 13 earlier blocks used the same prompts. Repeated rows and the independently computed comparison must reproduce exactly.",
        "",
    ]
    if not rank.READY.exists():
        rank.states.checked()
        return body
    doc = rank.checked()
    rows = []
    for n in rank.BUDGETS:
        picked = set(map(tuple, doc[rank.PAIRED][str(n)][0]))
        for arm in rank.ARMS:
            ids, train, test = doc[arm][str(n)]
            shared = len(set(map(tuple, ids)) & picked)
            rows.append(
                row(
                    n,
                    arm,
                    n * 3 * rank.W * 110,
                    shared,
                    *[f"{v:.2%}" for v in train + test],
                )
            )
    return [
        *body,
        "Bytes are the theoretical base matrix reduction. Shared counts groups also selected by the paired criterion. Errors are root mean square relative discrepancies across blocks if each block receives its original input. A changed state can propagate into later blocks. Only a separate execution can measure that effect.",
        "",
        *table(
            "Groups/Choice/Bytes/Shared/Fit prompt/Fit change/Fit command/Check prompt/Check change/Check command",
            rows,
            2,
        ),
    ]
