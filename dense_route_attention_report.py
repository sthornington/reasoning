"""Score projected-attention transfers and compare both unmodified histories."""

import dense_route_attention as t
from dense_channel_report import table
from followups import row

START = "**Which projected attention outputs transfer the card effect?**"


def results(rows, scores):
    def gap(left, right):
        return sum(
            ((x[0] - x[1]) - (y[0] - y[1])) ** 2
            for x, y in zip(left, right, strict=True)
        )

    gold = [
        t.base.trace.x.gain.tab.ACTIONS[t.a.e.target(q, source)]
        for _, q, source, _ in rows
    ]
    winner = t.base.trace.t.path.winner
    target = [z["target"] for z in scores]
    other = [z["other"] for z in scores]
    ref = gap(other, target)
    if not ref > 0 or len(rows) != 48:
        raise ValueError("Unidentified contrast")

    def hits(values):
        return {
            r[0] for r, v, k in zip(rows, values, gold, strict=True) if winner(v) == k
        }

    before = hits(other)
    for label in ("other", "target", *t.GROUPS, *t.SINGLE):
        values = [z[label] for z in scores]
        after = hits(values)
        yield (
            label,
            gap(values, target) / ref,
            sum(winner(x) != winner(y) for x, y in zip(values, other, strict=True)),
            len(after),
            len(after - before),
            len(before - after),
            *t.a.paired(after),
        )


def report():
    p = t.stage()
    controls, tests = [], []
    for w in t.base.DIMS:
        if not p.marker(w).exists():
            continue
        rows, doc = p.checked(w)
        prior, prev = t.base.checked(w)
        if prior != rows:
            raise ValueError("Changed panel")
        for label in ("target", "other"):
            z = [
                (x[label], y[label])
                for x, y in zip(prev["scores"], doc["scores"], strict=True)
            ]
            win = t.base.trace.t.path.winner
            controls.append(
                row(
                    w,
                    label,
                    sum(x != y for x, y in z),
                    sum(win(x) != win(y) for x, y in z),
                    f"{doc['seconds']:.2f}",
                )
            )
        for label, error, *vals in results(rows, doc["scores"]):
            tests.append(row(w, label, f"{error:.6g}", *vals))
    if not tests:
        return []
    return [
        START
        + " [Procedure](ACTIVATIONS.md#which-attention-outputs-carry-the-change). Changes in the unedited scores and leading token compare this measurement with the residual exchange. Time covers all conditions for the file. Substitution across all layers recovered the donor's final normalized state and recorded scores. Self replacement, rollback and repeats matched the original controls.",
        "",
        *table("File/History/Scores changed/Token changed/Seconds", controls, 2),
        "Before means layers 3 through 8, Middle means 9 through 14, After means 15 through 20 and Outside excludes only Middle. Each numbered row substitutes one layer. Error divides squared margin error from Target by the corresponding error of Other. Changed counts leading tokens differing from Other. Gains and losses compare with Other. The last three columns require both opposite decisions, both measurement assignments or all four decisions. No citations were generated.",
        "",
        *table(
            "File/Attention/Error/Changed/Solved/Gained/Lost/Comparisons/Assignments/Complete",
            tests,
            2,
        ),
    ]
