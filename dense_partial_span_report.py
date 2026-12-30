"""Separate opportunities to recover an immediate answer from all target changes."""

import dense_partial_span as m
from followups import row

TITLE = "### Does moving a longer span recover the deduction?"


def counts(rows):
    out = []
    for j in range(len(m.POLICIES)):
        regains = possible = gains = lost = correct = 0
        for _, _, results in rows:
            base, actual = results[0][1], results[1][1]
            hit = results[j][1]
            possible += actual and not base
            regains += actual and not base and hit
            gains += hit and not base
            lost += base and not hit
            correct += hit
        out.append([correct, gains, lost, regains, possible])
    return out


def passed(stats):
    v = stats["change"]
    window = m.POLICIES.index("window")
    return all(
        v[window][3] > v[m.POLICIES.index(key)][3]
        for key in ("learned", "mark", "window random")
    ) and all(stats[k][window][2] == 0 for k in ("stable", "equivalent"))


def lines(outcomes):
    summary, details = [], []
    for arm, panels in outcomes.items():
        for split, cases in panels.items():
            stats = {k: counts(v) for k, v in cases.items()}
            change = cases["change"]
            relative = sum(r[0] for r in change) / sum(r[1] for r in change)
            summary.append(
                row(
                    arm,
                    split,
                    f"{relative:.6f}",
                    stats["change"][1][0],
                    stats["change"][1][4],
                    "yes" if passed(stats) else "no",
                )
            )
            for kind, rows in stats.items():
                for key, (n, gain, loss, hit, total) in zip(
                    m.POLICIES, rows, strict=True
                ):
                    details.append(
                        row(arm, split, kind, key, n, gain, loss, f"{hit}/{total}")
                    )
    return [
        "Energy is the share of squared displacement between the original and donor states captured by the learned directions at the mark, before rounding. The summary uses only exchanges that should change the answer. Actual counts successful answers on the recombined input. Opportunities exclude cases in which the recipient already produced the target. A pass requires the window to recover more of those opportunities than the learned, mark and window random conditions, without losing successes on stable or equivalent cases.",
        "",
        "| File | Split | Energy | Actual /32 | Opportunities | Passed |",
        "|---|---|---:|---:|---:|---|",
        *summary,
        "",
        "Gains and losses compare with the unchanged recipient on the same target. Recovered counts successes within the available opportunities. A zero denominator means there was no such opportunity.",
        "",
        "| File | Split | Type | Condition | Correct /32 | Gained | Lost | Recovered |",
        "|---|---|---|---|---:|---:|---:|---:|",
        *details,
        "",
    ]


def report():
    if not m.d.DONE.exists():
        return []
    text = [
        TITLE,
        "",
        "The [follow-up](ACTIVATIONS.md#is-the-two-clue-state-spread-over-several-positions) compares the learned directions with replacing the whole state at the end of clue two (mark) or the last 24 states up to that point (window). Random shifts match the length at each position. Actual prompt gives the model the complete recombined input. All conditions close the work field immediately and score the target on correct token histories. Each type has 32 directed exchanges from eight groups, with repeated targets. A window can carry the actual words of a clue.",
        "",
    ]
    if not m.DONE.exists():
        return text + ["The span comparison is pending.", ""]
    return text + lines(m.checked())
