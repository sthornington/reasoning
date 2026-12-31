"""Separate constant verdict shifts on the original fit from other observed changes."""

from statistics import mean

import dense_compare_report as original
from dense_channel_report import table
from followups import row

c, s = original.c, original.s
START = "**Did the earlier lookup result need more than a constant?**"


def contrasts(old, new, n):
    if n < 1 or len(old) != len(new) or len(old) < 2 * n:
        raise ValueError("Missing original or held scores")
    a, b = [
        mean(y[k] - x[k] for x, y in zip(old[:n], new[:n], strict=True)) for k in (4, 5)
    ]
    delta = (a - b) / 2

    def apply(rows, u, v):
        return [z[:4] + [z[4] + u, z[5] + v] + z[6:] for z in rows[n : 2 * n]]

    return (a, b), {
        "base": old[n : 2 * n],
        "constant": apply(old, a, b),
        "remove both": apply(new, -a, -b),
        "remove gap": apply(new, -delta, delta),
        "actual": new[n : 2 * n],
    }


def report():
    if not c.marker(c.RESET).exists():
        return []
    c.checked(c.RESET)
    old = c.checked(c.BASE)["rows"]
    keys = [q[0] for q in s.cases()[1][s.N :]]
    yes, no = c.trace.x.TARGETS[4:6]
    effects, pairs = [], []
    for m in c.MODES:
        (a, b), arms = contrasts(old, c.checked(m)["rows"], s.N)
        decisions = {k: [c.trace.winner(x) for x in v] for k, v in arms.items()}
        full = decisions["actual"]
        base = decisions["base"]
        changed = {i for i, v in enumerate(full) if v != base[i]}
        correct = {}
        for k, vals in decisions.items():
            solved = {
                z
                for z, v in zip(keys, vals, strict=True)
                if v == (yes if z[1] == z[2] else no)
            }
            correct[k] = original.recall.actions(solved)
            same = {i for i, v in enumerate(vals) if v == full[i]}
            effects.append(
                row(
                    m,
                    k,
                    len(solved),
                    *s.a.paired(solved),
                    len(same),
                    len(changed & same),
                    sum(i not in changed and v != base[i] for i, v in enumerate(vals)),
                )
            )
        x, y = correct["constant"], correct["actual"]
        pairs.append(
            row(
                m,
                f"{a:.5f}",
                f"{b:.5f}",
                len(correct["base"]),
                len(x),
                len(y),
                len(x & y),
                len(y - x),
                len(x - y),
            )
        )
    return [
        START
        + " [Procedure](ACTIVATIONS.md#how-much-more-than-a-constant-did-the-lookup-gain-require). The first two columns after the name are mean changes on the fitting histories. Compare complete opposite pairs on 96 earlier check histories. Gains and losses compare the full edit with moving the two verdict scores by those constants alone.",
        "",
        *table("Edit/YES/NO/Base/Constant/Actual/Both/Gained/Lost", pairs, 1),
        "Remove both subtracts the two means from the edited scores. Remove gap subtracts only their difference, preserving their sum. Agreement counts leading tokens matching the edited file. Matched counts actual changes that were reproduced. False counts changes when the edited file did not change the token. This diagnostic measures first tokens alone.",
        "",
        *table(
            "Edit/Condition/Right/Opposite/Swapped/All/Agreement/Matched/False",
            effects,
            2,
        ),
    ]
