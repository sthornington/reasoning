"""Replication after freezing the two-channel experiment and its controls."""

from functools import cache

import dense_switch_repeat as x
import dense_switch_report as w
from dense_channel_report import table
from followups import row

v, s, c = x.v, x.s, x.c
START = "**Do the two changed channels survive a fresh draw?**"
FAMILIES = (*x.KINDS, "all")


@cache
def scorer():
    y = x.j.d.previous.isolate(w)
    y.s = x.panel()
    return y.metrics


def outcomes(qs, doc):
    stats = scorer()(qs, doc["rows"])
    hits = set()
    valid = set()
    for q, (_, text, _, done, _) in zip(qs, doc["rows"], strict=True):
        if done and text.strip().upper() == q.answer:
            hits.add(q.uid)
    for group in {q.group for q in qs}:
        prompts = [q.uid for q in qs if q.group == group]
        if len(prompts) != 12:
            raise ValueError("Broken group")
        if all(k in hits for k in prompts):
            valid.add(group)
    for k in FAMILIES:
        groups = {q.group for q in qs if k == "all" or q.kind == k}
        ids = {q.uid for q in qs if k == "all" or q.kind == k}
        counts, sets = stats[k]
        sets["groups"] = valid & groups
        sets["replies"] = hits & ids
        if counts[-1] != len(sets["groups"]) or counts[3] != len(sets["replies"]):
            raise ValueError("Wrong comparison")
    return stats


def report():
    z = x.student()
    if not z.marker(c.RESET).exists():
        return []
    qs = x.panel().study()[s.TEST]
    costs, rows, changes, retained = [], [], [], []
    teacher = None
    if x.teacher().marker(s.TEST).exists():
        doc = x.teacher().checked(s.TEST)
        teacher = outcomes(qs, doc)
        rows.extend(row("120B", v.LONG, k, *teacher[k][0]) for k in FAMILIES)
        costs.append(
            row(
                "120B",
                v.LONG,
                sum(r[2] for r in doc["rows"]),
                "—",
                f"{sum(doc['seconds']):.2f}",
                "—",
            )
        )
    for mode, labels in ((v.SHORT, x.DIRECT), (v.LONG, x.RESERVE)):
        if not z.marker(c.RESET, mode).exists():
            continue
        z.checked(c.RESET, mode)
        old = z.checked(c.BASE, mode)
        base = outcomes(qs, old)
        for m in labels[:-1]:
            doc = z.checked(m, mode)
            new = outcomes(qs, doc)
            costs.append(
                row(
                    m,
                    mode,
                    sum(r[2] for r in doc["rows"]),
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{doc['seconds']:.2f}",
                    sum(
                        a[1] != b[1]
                        for a, b in zip(old["rows"], doc["rows"], strict=True)
                    ),
                )
            )
            for k in FAMILIES:
                rows.append(row(m, mode, k, *new[k][0]))
                if m == c.BASE:
                    continue
                for kind in ("replies", "letters", "both", "groups"):
                    u, b = base[k][1][kind], new[k][1][kind]
                    changes.append(
                        row(
                            m,
                            mode,
                            k,
                            kind,
                            len(u),
                            len(b),
                            len(u & b),
                            len(b - u),
                            len(u - b),
                        )
                    )
                    if teacher:
                        g = teacher[k][1][kind]
                        retained.append(
                            row(m, mode, k, kind, len(g), *w.earlier.retained(u, b, g))
                        )
    lines = [
        START
        + " [Fresh comparison protocol](ACTIVATIONS.md#does-the-two-channel-comparison-survive-a-fresh-draw). No fitting. Every group has two premises, two question directions and three answer codes. Letters requires both opposite questions under both assignments. Both also requires the word answers. Complete requires all twelve replies. Every finished panel restored the original replies.",
        "",
        *table(
            "File/Mode/Family/Asked/Valid/Yes/Right/Word/AB/BA/Letters/Both/Complete",
            rows,
            3,
        ),
        "Changes from the unedited 2.98B file under the same allowance. Groups counts all twelve answers together.",
        "",
        *table("File/Mode/Family/Unit/Before/After/Both/Gained/Lost", changes, 4),
        "Direct allows 24 tokens. Reserve allows 768. Costs exclude load. Changed counts final replies different from the unedited student.",
        "",
        *table("File/Mode/Tokens/MiB/Seconds/Changed", costs, 2),
    ]
    if retained:
        lines += [
            "Retention among 120B successes only. Direct has a shorter student allowance.",
            "",
            *table(
                "File/Mode/Family/Unit/Teacher/Before/After/Both/Gained/Lost/Neither",
                retained,
                4,
            ),
        ]
    return lines
