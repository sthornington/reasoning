"""Aggregate movement of verified answers at the first changed choice."""

from collections import Counter
from statistics import median

import dense_fork as f
from followups import row

TITLE = "### Which decisions follow the first different token?"


def hits(case, choices):
    return [
        [
            done and text.casefold() == case.answer.casefold()
            for text, _, done, _ in replies
        ]
        for replies in choices
    ]


def summary(rows):
    out = Counter()
    for case, (_, _, _, choices) in rows:
        a, b = hits(case, choices)
        group = (
            "dual"
            if a[0] and not b[0]
            else "self"
            if b[0] and not a[0]
            else "both"
            if a[0]
            else "neither"
        )
        out[group] += 1
        for j, policy in enumerate(f.ACTIONS[1:], 1):
            if group in ("dual", "self"):
                if a[j] == b[j]:
                    key = "both" if a[j] else "neither"
                else:
                    key = "original" if a[0] == a[j] else "donor"
            else:
                key = (
                    "both"
                    if a[j] and b[j]
                    else "neither"
                    if not a[j] and not b[j]
                    else "dual"
                    if a[j]
                    else "self"
                )
            out[group, policy, key] += 1
            for i, v in enumerate((a, b)):
                out[i, policy, "gain"] += int(v[j] and not v[0])
                out[i, policy, "loss"] += int(v[0] and not v[j])
    return out


def counts(data):
    sites, results, other, decisions = [], [], [], []
    for split, rows in data.items():
        if not rows:
            continue
        positions = [entry[0] + 1 for _, entry in rows if entry[0] >= 0]
        gaps = [
            abs(a - b)
            for _, (fork, _, g, _) in rows
            if fork >= 0
            for a, b in zip(g[::2], g[1::2], strict=True)
        ]
        labels = Counter(f.STAGES[z[1]] for _, z in rows)
        sites.append(
            row(
                split,
                len(rows),
                *(labels[k] for k in f.STAGES),
                f"{median(positions):g}" if positions else "–",
                f"{median(gaps):.4f}" if gaps else "–",
            )
        )
        table = summary(rows)
        for policy in f.ACTIONS[1:]:
            for start in ("dual", "self"):
                effect = [
                    table[start, policy, k]
                    for k in ("original", "donor", "both", "neither")
                ]
                if sum(effect) != table[start]:
                    raise ValueError("Inconsistent outcomes")
                results.append(row(split, start, policy, table[start], *effect))
            for start in ("both", "neither"):
                other.append(
                    row(
                        split,
                        start,
                        policy,
                        table[start],
                        *(
                            table[start, policy, k]
                            for k in ("dual", "self", "both", "neither")
                        ),
                    )
                )
            for j, arm in enumerate(f.ARMS):
                decisions.append(
                    row(
                        split,
                        arm,
                        policy,
                        table[arm] + table["both"],
                        table[j, policy, "gain"],
                        table[j, policy, "loss"],
                    )
                )
    return [
        "Count only the teacher's successes. Work, Stop and Answer locate the first unmasked difference. Stop includes choices involving end of reply or closure of work. Median position counts the first generated token as one. Gap is the median absolute logit difference between the donor and third token under the recipient, pooling both directions.",
        "",
        "| Split | Teacher | Same | Work | Stop | Answer | Median position | Gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *sites,
        "",
        "When only one student was right, Original means that student alone stayed right and Reversed means the other student alone became right. Both and Neither refer to outcomes after both interventions. A reversal can occur without reproducing the other student's exact wrong answer.",
        "",
        "| Split | Initial winner | Forced choice | Cases | Original | Reversed | Both | Neither |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *results,
        "",
        "The remaining questions began with both students correct or both incorrect.",
        "",
        "| Split | Initially | Forced choice | Cases | Only Dual | Only Self | Both | Neither |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *other,
        "",
        "Each direction is also counted separately against its own original answers.",
        "",
        "| Split | Recipient | Forced choice | Original correct | Gained | Lost |",
        "|---|---|---|---:|---:|---:|",
        *decisions,
        "",
    ]


def report():
    if not f.READY.exists():
        return []
    lines = [
        TITLE,
        "",
        "In this [first-choice intervention](ACTIVATIONS.md#does-the-first-different-token-decide-the-result) Dual and Self each answer independently. Exchange forces the other student's first differing choice for one position. Third forces a different token with the closest logit to that choice. The recipient then finishes with its own weights. Only the 128 questions withheld from deduction training enter this test. Questions within a family share clues. This is a diagnostic on a known comparison.",
        "",
    ]
    if not f.DONE.exists():
        return lines + ["The reciprocal interventions are pending.", ""]
    panel = f.t.study()
    verified = f.t.teacher(panel)[f.t.N :]
    linked = [
        (q, item)
        for q, item, ok in zip(panel[0][f.t.N :], f.checked(), verified, strict=True)
        if ok
    ]
    groups = {"all": linked}
    for split in f.t.gen.SPLITS:
        if split != "fit":
            groups[split] = [(q, item) for q, item in linked if q.split == split]
    return lines + [
        "All original answers and stopping records agreed with both earlier orders. Reopening the adapters reproduced each full trajectory.",
        "",
        *counts(groups),
    ]
