"""Pair the physical readout changes with exact replies and independent sessions."""

import dense_three_evidence_trial as study
import dense_three_order_report as prior
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row
from width_study import read

TITLE = "**Can two residual projections replace three opening rows in the file?**"
ANCHOR = "can-two-residual-projections-replace-three-opening-rows-in-the-file"
audit = isolated(prior.first.tools)
audit.study, audit.fit = study.sessions, study.model


def milestones():
    for c in study.axes.CUTS:
        yield study.marker(c)
        yield study.trial.marker(c)
        yield study.sessions.engine.marker(c)
        for p in prior.first.tools.PANELS:
            yield study.sessions.test.marker(c, p)


def sizes(c):
    study.checked(c)
    body = read(study.time.cap.export.READY)["data"]["files"][c]
    rows = []
    for a in study.ORDER[:-1]:
        n = study.head(c, a).stat().st_size
        short = a not in (study.BASE, study.FLOOR, study.FIRST)
        rows.append(
            row(a, n, body["bytes"] + n, 19710 if short else 0, 78832 if short else 0)
        )
    return rows


def replies(c):
    study.verify(c)
    z = study.trial.stage(c)
    qs, targets, _ = prior.teacher()
    roles = prior.first.fit.held_roles()
    before = {}
    scores, costs, pairs = [], [], []
    for a in study.ORDER[:-1]:
        raw, _, sec, rss = z.checked(study.PANEL, a)
        costs.append(row(a, f"{sec:.2f}", f"{rss:.1f}"))
        for i, label in enumerate(("Initial", "Reordered")):
            sample = raw[384 * i : 384 * (i + 1)]
            start, exact = prior.first.outcomes(
                qs[i], [(s, t[-1] == 2) for t, s in sample]
            )
            before.setdefault(i, exact)
            scores.append(
                row(
                    label,
                    a,
                    len(start),
                    *prior.counts(roles, exact),
                    *prior.first.tools.prior.retention(before[i], exact, targets[i][1]),
                )
            )
            counts = prior.first.fit.paired([k in exact for k in range(384)], roles)
            pairs.append(row(label, a, *counts))
    return [
        "Each order repeats 384 questions. First counts correct opening actions. The three action columns require exact text and termination. Gained and Lost count changes on the same teacher successes relative to Omit. The initial omission baseline repeated, all comparison traces matched and rollback reproduced all 768 replies. All arms with the same first token also produced the same continuation.",
        "",
        *table(
            "Order/Write/First/Catalog/Date/Verdict/Exact/Teacher/Kept/Missed/Gained/Lost",
            scores,
            2,
        ),
        "Exact paired replies out of 288 changed and 288 stable pairs per order. Groups require all eight replies in a group of related histories, out of 48 groups.",
        "",
        *table("Order/Write/Exact/Change/Stable/Groups", pairs, 2),
        "Seconds cover generation across both orders and the repeated controls. RSS is peak host process memory in MiB.",
        "",
        *table("Write/Seconds/RSS", costs, 1),
    ]


def report():
    cuts = [c for c in study.axes.CUTS if study.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Omit uses the three original opening rows on the first token only. Floor also removes the minimum score at that step. Three limits that competition to the opening actions. The smaller files remove those rows physically and read blocks 11 and 13. Labels uses exact interventions. Teacher and Rotated use the changes in the teacher’s scores or changes shifted by a group. Negate-card and Negate-date reverse one entire row of Labels. All retain the same detector, comparison and continuation mechanism.",
        "",
    ]
    for c in cuts:
        out.extend(
            [
                f"**{c}**. Total includes the base file, adapter and decision head. Savings compare with Omit. These are file sizes and changes in the number of stored coefficients. They exclude the executable and do not imply smaller runtime memory.",
                "",
                *table(
                    "Write/Head bytes/Total bytes/Fewer coefficients/Fewer bytes",
                    sizes(c),
                    1,
                ),
            ]
        )
        if study.trial.marker(c).exists():
            out.extend(replies(c))
        if study.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Omit")
                for line in audit.tools(c)
            )
        panels = [
            p
            for p in prior.first.tools.PANELS
            if study.sessions.test.marker(c, p).exists()
        ]
        if panels:
            out.extend(
                [
                    "Independent unaided controls, relative to Omit.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [q for p in panels for q in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    return out
