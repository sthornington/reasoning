"""First-token effects when the same repeated lookup changes only its subject."""

import dense_route_exchange as t
from dense_channel_report import table
from followups import row

a = t.a
START = "**At which layer does the repeated card affect the suffix?**"


def compare(rows, results):
    gold = [t.trace.x.gain.tab.ACTIONS[a.e.target(q, cat)] for _, q, cat, _ in rows]
    donor = [x["target"] for x in results]
    other = [x["other"] for x in results]
    win = t.trace.t.path.winner

    def distance(seq):
        return sum(
            ((x[0] - x[1]) - (y[0] - y[1])) ** 2
            for x, y in zip(seq, donor, strict=True)
        )

    ref = distance(other)
    if not ref > 0 or len(rows) != 48:
        raise ValueError("Missing contrast")

    def outcomes(seq):
        return {r[0] for r, z, k in zip(rows, seq, gold, strict=True) if win(z) == k}

    base = outcomes(other)
    for label in (
        "other",
        "target",
        *(f"{i}-{k}" for i in t.LAYERS for k in t.PARTS[:-1]),
    ):
        trial = [x[label] for x in results]
        solved = outcomes(trial)
        diff = [
            sum(win(x) != win(z) for x, z in zip(trial, s, strict=True))
            for s in (other, donor)
        ]
        yield (
            label,
            distance(trial) / ref,
            *diff,
            len(solved),
            len(solved - base),
            len(base - solved),
            *a.paired(solved),
        )


def report():
    values, controls = [], []
    for w in t.DIMS:
        if not t.marker(w).exists():
            continue
        rows, data = t.checked(w)
        server = a.checked(w)[1]["replies"]
        for m in ("target", "other"):
            agreed = disagreed = 0
            for z, answer in zip(data["scores"], server[m + "0"], strict=True):
                if answer[0] != "answer":
                    continue
                token = t.trace.x.gain.tab.ACTIONS[answer[1].split()[0]]
                if token == t.trace.t.path.winner(z[m]):
                    agreed += 1
                else:
                    disagreed += 1
            controls.append(
                row(
                    w,
                    m,
                    agreed,
                    disagreed,
                    48 - agreed - disagreed,
                    f"{data['seconds']:.2f}",
                )
            )
        for label, error, *counts in compare(rows, data["scores"]):
            values.append(row(w, label, f"{error:.6g}", *counts))
    if not controls:
        return []
    return [
        START
        + " [Procedure](ACTIVATIONS.md#where-does-the-repeated-card-enter-the-decision). Each full transfer reproduced the target's final normalized state and scores. Self exchange, rollback and repeated cases reproduced their controls. Agreement compares the leading native token with valid server answers. Seconds cover the entire exchange experiment per file.",
        "",
        *table("Width/History/Agree/Disagree/No answer/Seconds", controls, 2),
        "Each row changes the recipient history with the irrelevant repeat. Prefix ends at the last differing token. Suffix covers all following positions. Error is squared error in the yes versus no margin relative to the unmodified difference. Changed counts all leading token differences from Other. Different counts differences from Target. Gained and Lost compare with Other. The last three columns count pairs or all four choices per name. These are immediate choices only.",
        "",
        *table(
            "Width/Intervention/Error/Changed/Different/Solved/Gained/Lost/Comparisons/Assignments/Complete",
            values,
            2,
        ),
    ]
