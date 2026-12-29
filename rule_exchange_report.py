"""Contrast correct totals, sensitivity to the early and late change and work exchanges."""

import re

import rule_balance_exchange as ex
from followups import row


def measures(qs, answers, bit=0):
    if len(qs) != len(answers) or len(qs) % 4 or bit not in (0, 1, 2):
        raise ValueError("Unmatched samples")
    right = {i for i, a in enumerate(answers) if a == qs[i].answer}
    conflict = (
        sum(a == qs[i ^ bit].answer for i, a in enumerate(answers)) if bit else "—"
    )
    tally = []
    for flag in (2, 1):
        duos = [(i, i ^ flag) for i in range(len(answers)) if not i & flag]
        tally.extend(
            [
                sum(i in right and j in right for i, j in duos),
                sum(
                    bool(answers[i] and answers[j])
                    and int(answers[i]) - int(answers[j]) == 1
                    for i, j in duos
                ),
            ]
        )
    return [
        len(right),
        sum(not a for a in answers),
        *tally,
        sum({i, i + 1, i + 2, i + 3} <= right for i in range(0, len(qs), 4)),
        conflict,
    ]


def compare(qs, before, after):
    if len(before) != len(after) or len(qs) != len(before) or len(qs) % 4:
        raise ValueError("Incomplete experiment")
    a, b = [
        {i for i, (q, p) in enumerate(zip(qs, col, strict=True)) if q.answer == p}
        for col in (before, after)
    ]
    net = [
        len(b & group) - len(a & group)
        for group in (set(range(i, i + 4)) for i in range(0, len(qs), 4))
    ]
    return [
        len(a),
        len(b),
        len(b - a),
        len(a - b),
        sum(x > 0 for x in net),
        sum(x < 0 for x in net),
        net.count(0),
    ]


def numbers(ids):
    text = "".join(chr(x - 1000) if 1048 <= x <= 1057 else " " for x in ids)
    return set(re.findall("[0-9]+", text))


def overlap(drafts, readers):
    if len(drafts) != 2 or not readers:
        return []
    qs = ex.cases()
    widths = ex.lengths({k: v["work"] for k, v in drafts.items()})
    counts = []
    for start, label in ((0, "Fit"), (ex.SIZE, "Check")):
        indices = set(range(start, start + ex.SIZE))
        for mode in ("full", "matched"):
            totals, products = {}, {}
            for w, d in drafts.items():
                seen = {
                    i: numbers(
                        d["work"][i][: None if mode == "full" else widths[i // 4]]
                    )
                    for i in indices
                }
                totals[w] = {i for i in indices if qs[i].answer in seen[i]}

                def product(i):
                    x, y, *_ = map(int, re.findall(r"[0-9]+", qs[i].prompt))
                    return str(x * y)

                products[w] = {i for i in indices if product(i) in seen[i]}
            absent = indices - set.union(*totals.values())
            for reader, d in readers.items():
                for w in ex.ROLES:
                    right = {i for i in indices if d[w + "-" + mode][i] == qs[i].answer}
                    counts.append(
                        row(
                            label,
                            mode,
                            reader,
                            w,
                            len(products[w]),
                            len(totals[w]),
                            len(right & totals[w]),
                            len(absent),
                            len(right & absent),
                            len({i // 4 for i in right & absent}),
                        )
                    )
    return [
        "### Did the work already contain the answer?",
        "",
        "This follow-up checks complete runs of decimal digits anywhere in the supplied work. Product counts appearances of the correct initial multiplication. Total counts appearances of the correct final answer. Right shown counts correct answers when that number appeared. Neither restricts both writers to the same questions where neither work excerpt contained the right total. Right unseen and Families count successes there and distinct groups with at least one success. A number can appear by coincidence. Its absence still allows intermediate hints. This subset was identified after the exchange.",
        "",
        "| Split | Work | Reader | Writer | Product | Total | Right shown | Neither | Right unseen | Families |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        *counts,
        "",
    ]


def report():
    if not ex.INPUTS.exists():
        return []
    header = [
        "### Where does the one-unit arithmetic response survive?",
        "",
        "The [work exchange](ACTIVATIONS.md#did-narrowing-damage-arithmetic-during-the-work-or-at-the-answer) uses twelve families per split. Early and Final each count the 24 pairs where that withdrawal increases by one. Both requires two correct totals. Change only requires the right one-unit difference. All counts families with all four correct totals. Other counts answers matching the conflicting work's question. Invalid includes unfinished and non-integer replies.",
        "",
        "During is the full trained student. Shield uses the smaller file. Autonomous scores the original generation. Full gives the reader the writer's complete work. Matched, Earlier and Final truncate all eight paths in each family to their common length before answering. Earlier and Final supply work from the question changing that withdrawal. Only autonomous rows measure unaided deployment.",
        "",
    ]
    rows, changes, lengths = [], [], []
    drafts = {
        k: ex.checked(k, "draft") for k in ex.ROLES if ex.marker(k, "draft").exists()
    }
    readers = {
        k: ex.checked(k, "answer") for k in ex.ROLES if ex.marker(k, "answer").exists()
    }
    for j, split in enumerate(("Fit", "Check")):
        sl = slice(j * ex.SIZE, (j + 1) * ex.SIZE)
        qs = ex.cases()[sl]
        for reader, d in drafts.items():
            baseline = d["answers"][sl]
            rows.append(
                row(split, reader, reader, "autonomous", *measures(qs, baseline))
            )
            if reader not in readers:
                continue
            r = readers[reader]
            rows.append(row(split, reader, "—", "empty", *measures(qs, r["empty"][sl])))
            for writer in ex.ROLES:
                for mode in ex.MODES:
                    values = r[f"{writer}-{mode}"][sl]
                    rows.append(
                        row(
                            split,
                            reader,
                            writer,
                            mode,
                            *measures(qs, values, ex.ALTER.get(mode, 0)),
                        )
                    )
            own = r[reader + "-full"][sl]
            changes.append(
                row(split, reader, "Replay own", *compare(qs, baseline, own))
            )
            for mode in ("full", "matched"):
                changes.append(
                    row(
                        split,
                        reader,
                        mode + " writer",
                        *compare(qs, r["shield-" + mode][sl], r["during-" + mode][sl]),
                    )
                )
        if len(readers) == 2:
            for writer in ex.ROLES:
                for mode in ("full", "matched"):
                    changes.append(
                        row(
                            split,
                            writer,
                            mode + " reader",
                            *compare(
                                qs,
                                readers["shield"][writer + "-" + mode][sl],
                                readers["during"][writer + "-" + mode][sl],
                            ),
                        )
                    )
        if len(drafts) == 2:
            limits = ex.lengths({k: d["work"] for k, d in drafts.items()})[
                j * ex.FAMILIES : (j + 1) * ex.FAMILIES
            ]
            lengths.append(
                row(
                    split,
                    *[
                        f"{sum(map(len, drafts[k]['work'][sl])) / ex.SIZE:.1f}"
                        for k in ex.ROLES
                    ],
                    min(limits),
                    f"{sum(limits) / len(limits):.1f}",
                    max(limits),
                )
            )
    if not rows:
        return header + [
            "The prompts are fixed. Independent calculations are pending.",
            "",
        ]
    return [
        *header,
        "| Split | Reader | Writer | Work | Right | Invalid | Early both | Change | Final both | Change | All | Other |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Writer and reader comparisons replace Shield with During, keeping the named side fixed. Replay own compares the original answer with generating again after the same work. Better, worse and tied count families.",
        "",
        "| Split | Fixed | Changed | Before | After | Gained | Lost | Better | Worse | Tied |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *changes,
        "",
        "Mean work lengths are in tokens. The last three columns summarize common lengths per family.",
        "",
        "| Split | During | Shield | Min | Mean | Max |",
        "|---|---:|---:|---:|---:|---:|",
        *lengths,
        "",
        *overlap(drafts, readers),
    ]
