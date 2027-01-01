"""Prospective transfer of locked two-row fits to new subjects and dates."""

import dense_three_domain_report as base
import dense_three_month_trial as t
from dense_channel_report import table
from followups import row

TITLE = "**Do the two evidence rows generalize when the wrong month comes earlier?**"
ANCHOR = "do-the-two-evidence-rows-generalize-when-the-wrong-month-comes-earlier"
data = t.data


def milestones():
    yield data.REF
    for c in t.fit.a.CUTS:
        yield t.marker(c)


def roles(qs):
    names = ["FACT", "WEB", "YES", "NO"]
    return [min(2, names.index(q["gold"].split()[0])) for q in qs]


def summary(hits, qs):
    labels = roles(qs)
    if len(qs) != data.N or not hits <= set(range(data.N)):
        raise ValueError("Wrong case count")
    exact = [i in hits for i in range(data.N)]
    paired = []
    for k in (-1, 1):
        mask = data.select_eight(exact, k)
        targets = data.select_eight(labels, k)
        change = base.fit.paired(mask, targets)[1]
        date = sum(
            int(mask[i] and mask[i + 2])
            for j in range(0, len(mask), 8)
            for i in (j + 4, j + 5)
        )
        paired.extend((change, date))
    return [
        len(hits),
        *(sum(labels[i] == j for i in hits) for j in range(3)),
        *paired,
        sum(all(exact[j : j + 12]) for j in range(0, data.N, 12)),
        sum(exact[j] and exact[j + data.HALF] for j in range(data.HALF)),
    ]


def sensitivity(qs, before, after, teacher):
    changes = []
    for i in range(12):
        group = {j for j, q in enumerate(qs) if q["subject"] == i}
        if len(group) != 96:
            raise ValueError("Incomplete subject group")
        changes.append(len(after & teacher & group) - len(before & teacher & group))
    total = sum(changes)
    if len(qs) != 1152 or total != len(after & teacher) - len(before & teacher):
        raise ValueError("Unmatched teacher groups")
    return [
        total,
        sum(x > 0 for x in changes),
        changes.count(0),
        sum(x < 0 for x in changes),
        total - max(changes),
        total - min(changes),
    ]


def comparison(c, qs, teacher):
    t.verify(c)
    z = t.stage(c)
    rows = []
    arms = {}
    costs = []
    for m in t.ORDER[:-1]:
        raw, _, sec, rss = z.checked(t.PANEL, m)
        first, hits = base.outcomes(qs, [(text, ids[-1] == 2) for ids, text in raw])
        arms[m] = hits
        rows.append(row(m, len(first), *summary(hits, qs)))
        costs.append(row(m, t.head(c, m).stat().st_size, f"{sec:.2f}", f"{rss:.1f}"))
    overlap = []
    groups = []
    for a, b in [
        (t.BASE, t.LABEL),
        (t.LABEL, t.TEACHER),
        (t.LABEL, t.PROJECT),
        (t.SHAM, t.PROJECT),
        (t.PROJECT, t.WEIGHTED),
        (t.BASE, t.PROJECT),
    ]:
        l, r = arms[a], arms[b]
        groups.append(row(a, b, *sensitivity(qs, l, r, teacher)))
        overlap.append(
            row(
                a, b, len(r - l), len(l - r), *base.tools.prior.retention(l, r, teacher)
            )
        )
    detail = []
    for k, (noun, *_) in enumerate(data.TOPICS):
        for site in (0, 2):
            mask = {
                i
                for i, q in enumerate(qs)
                if q["topic"] == k and q["placement"] == site
            }
            for m, v in arms.items():
                detail.append(
                    row(
                        noun,
                        "First" if site == 0 else "Last",
                        m,
                        *base.tools.prior.retention(
                            arms[t.LABEL] & mask, v & mask, teacher & mask
                        ),
                    )
                )
    return [
        f"**{c}**. Omit uses the larger opening head. Labels and Teacher read two residuals. Project and Shuffled remove training directions. Weighted applies teacher changes to Project. Equal opening tokens yielded equal continuations. All upstream comparison traces matched and rollback restored the original replies.",
        "",
        *score_table(rows),
        "Added and Dropped are changes in exact replies against the reference. Gained and Lost restrict these to teacher successes.",
        "",
        *table(
            "Reference/Write/Added/Dropped/Right/Teacher/Kept/Missed/Gained/Lost",
            overlap,
            2,
        ),
        "Sensitivity to the twelve subject pairs. Net counts the change in retained teacher successes. Win, Tie and Loss count subject pairs across both topics and placements. Low and High are the smallest and largest net changes when leaving out one subject pair. This is a descriptive check on related histories.",
        "",
        *table("Reference/Write/Net/Win/Tie/Loss/Low/High", groups, 2),
        "By topic and placement of the observation, 288 histories per row. Gains and losses refer to Labels.",
        "",
        *table(
            "Topic/Observation/Write/Right/Teacher/Kept/Missed/Gained/Lost", detail, 3
        ),
        "Head bytes exclude the unchanged body. Seconds measure generation including repeated prompts. RSS is peak host process memory in MiB.",
        "",
        *table("Write/Head bytes/Seconds/RSS", costs, 1),
    ]


def score_table(rows):
    return table(
        "Write/First/Exact/Catalog/Date/Verdict/Earlier pairs/Date pair/Later pairs/Date pair/Groups/Both orders",
        rows,
        1,
    )


def report():
    if not data.REF.exists():
        return []
    qs = data.exam()
    teacher = data.teacher().checked()
    first, hits = base.outcomes(
        qs, [(text, done) for _, text, n, done in teacher["rows"]]
    )
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "These two topics and subject names were withheld from the fits. The 120B teacher and the smaller students receive the same history and a 24-token next reply. First counts opening actions and Exact requires the entire response and stop. The 1,152 histories contain 576 catalog requests, 384 date requests and 192 verdicts. Each direction has 576 changed pairs including 192 date-to-verdict pairs. These overlap on the in-month records. Groups require all twelve replies, out of 96 groups. Both orders counts identical questions solved in both placements out of 576.",
        "",
        *score_table([row("120B", len(first), *summary(hits, qs))]),
    ]
    for c in t.fit.a.CUTS:
        if t.marker(c).exists():
            out.extend(comparison(c, qs, hits))
    return out
