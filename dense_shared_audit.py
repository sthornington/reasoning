"""Decompose complete-search recoveries by whether the original first action worked."""

import dense_route_audit as audit
from followups import row


def opening(steps):
    return {uid for uid, code in steps.items() if code not in audit.CODES[:4]}


def compare(start, end):
    if set(start) != set(end) or not all(
        code in audit.CODES for data in (start, end) for code in data.values()
    ):
        raise ValueError("Missing cases or unknown failure")
    before, after = opening(start), opening(end)
    a, b = ({uid for uid, code in x.items() if code == "success"} for x in (start, end))
    return (
        len(after),
        len(after - before),
        len(before - after),
        len((b - a) - before),
        len((b - a) & before),
        len(a - b),
        sum(k[0] == "Search A" for k in b),
        sum(k[0] == "Search B" for k in b),
    )


def report(seen, layouts, methods):
    rows = []
    for k in layouts:
        if not all((k, m) in seen for m in methods):
            continue
        base = seen[k, methods[-1]]
        for arm in methods:
            rows.append(row(k, arm, *compare(base, seen[k, arm])))
    if not rows:
        return []
    return [
        "### Which searches needed a different first call?",
        "",
        "Each row reconciles the first failed action with all 192 independent scores. A correct opening needs both the tool and the argument. Opening gains and losses compare with the exact replay of the starting adapter, Live. Recovered searches divide into those with an incorrect opening in Live and those where Live first failed later. The final two columns split successes by catalog. These comparisons cannot assign a specific cause to later failures.",
        "",
        "| Cut | Edit | Correct opening | Opening gains | Opening losses | Recovered after bad opening | Recovered after good opening | Searches lost | A | B |",
        "|---|---|" + "---:|" * 8,
        *rows,
        "",
    ]
