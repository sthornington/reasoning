"""Measure the full-reply tradeoff of a more stable location score."""

import dense_three_order_report as r
import dense_three_subject_generate as m
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row
from width_study import read

f = m.fit
audit = isolated(r.first.tools)
audit.study, audit.fit = m.sessions, m.model
TITLE = "**Does the earlier date signal improve complete replies across layouts?**"
ANCHOR = "does-the-earlier-date-signal-improve-complete-replies-across-layouts"


def milestones():
    yield m.REF
    for c in f.f.CUTS:
        yield m.trial.marker(c)
        yield m.sessions.engine.marker(c)
        for k in r.first.tools.PANELS:
            yield m.sessions.test.marker(c, k)


def both(hits, n):
    if not hits <= set(range(2 * n)):
        raise ValueError("Out of panel")
    return {i for i in hits if i < n and i + n in hits}


def outcome(qs, replies):
    if len(qs) != 2 * m.data.N or len(replies) != len(qs):
        raise ValueError("Unmatched field layouts")
    return r.first.outcomes(qs, replies)


def by_layout(a, hits, starts, base, teacher, roles):
    rows = []
    for j, name in enumerate(("Original", "Moved")):
        domain = set(range(j * m.data.N, (j + 1) * m.data.N))
        local = hits & domain
        paired = r.first.fit.paired(
            [k in local for k in sorted(domain)], roles[: m.data.N]
        )
        rows.append(
            row(
                a,
                name,
                len(starts & domain),
                *r.counts(roles, local),
                *r.first.tools.prior.retention(base & domain, local, teacher & domain),
                paired[1],
                paired[3],
            )
        )
    return rows


def replies(c, qs, ref, roles):
    m.verify(c)
    z = m.trial.stage(c)
    body = read(f.f.prior.old.time.cap.export.READY)["data"]["files"][c]["bytes"]
    matched, rows, costs = [], [], []
    for a in f.ORDER[:-1]:
        raw, _, sec, rss = z.checked(m.PANEL, a)
        starts, hits = outcome(qs, [(v, t[-1] == 2) for t, v in raw])
        if a == f.BASE:
            base = hits
        rows.extend(by_layout(a, hits, starts, base, ref, roles))
        matched.append(
            row(
                a,
                *r.first.tools.prior.retention(
                    both(base, m.data.N), both(hits, m.data.N), both(ref, m.data.N)
                ),
            )
        )
        n = f.head(c, a).stat().st_size
        costs.append(row(a, n, body + n, f"{sec:.2f}", f"{rss:.1f}"))
    return [
        f"**{c}**. Both layouts of the same question must be correct. Gains and losses refer to the teacher successes kept by Joint. The original baseline, comparison traces and rollback all reproduced.",
        "",
        *table("Write/Both/Teacher/Kept/Missed/Gained/Lost", matched, 1),
        *details(rows),
        "Full deployment bytes include the unchanged body. Seconds include repeated prompts. RSS is peak host process memory in MiB.",
        "",
        *table("Write/Head bytes/Total bytes/Seconds/RSS", costs, 1),
    ]


def details(rows):
    return table(
        "Write/Layout/First/Catalog/Date/Verdict/Exact/Teacher/Kept/Missed/Gained/Lost/Change/Groups",
        rows,
        2,
    )


def report():
    if not m.REF.exists():
        return []
    qs = m.data.source() + m.data.exam()
    roles = r.first.fit.held_roles() * 4
    questions, targets, _ = r.teacher()
    if questions[0] + questions[1] != qs[: m.data.N]:
        raise ValueError("Changed teacher histories")
    records = m.teacher().checked()["rows"]
    see, hit = r.first.outcomes(
        qs[m.data.N :], [(text, final) for _, text, _, final in records]
    )
    first, ref = (
        {i + 384 * j for j, part in enumerate(targets) for i in part[k]} for k in (0, 1)
    )
    first.update(i + m.data.N for i in see)
    ref.update(i + m.data.N for i in hit)
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        f"The 120B teacher solved both field layouts of {len(both(ref, m.data.N))} of 768 supplied histories. First counts correct openings. Each layout has 576 pairs where the action must change and 96 groups of eight. Each row includes the two orderings of the evidence.",
        "",
        *details(by_layout("120B", ref, first, ref, ref, roles)),
        "Joint is the earlier 64-coefficient locator. Before and Current combine a pooled name match with selected activations immediately before or on the candidate. Local and Subject use just one signal. Other uses the wrong card during fitting.",
        "",
    ]
    for c in f.f.CUTS:
        if m.trial.marker(c).exists():
            out.extend(replies(c, qs, ref, roles))
        if m.sessions.engine.marker(c).exists():
            out.extend(
                x.replace("relative to Initial", "relative to Joint")
                for x in audit.tools(c)
            )
        panels = [
            k for k in r.first.tools.PANELS if m.sessions.test.marker(c, k).exists()
        ]
        if panels:
            out.extend(
                [
                    "Unaided reasoning relative to Joint.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [v for k in panels for v in audit.guard(c, k)],
                        3,
                    ),
                ]
            )
    return out
