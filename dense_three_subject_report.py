"""Separate evidence location, action selection and copying."""

import dense_three_evidence_trial_report as old
import dense_three_repeat_report as prior
import dense_three_subject_local as local
import dense_three_subject_month as month
import dense_three_subject_pool as pool
import dense_three_subject_shift as shift
import dense_three_subject_trial as m
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row
from width_study import read

TITLE = "**Can the student locate a date by binding it to the requested subject?**"
ANCHOR = "can-the-student-locate-a-date-by-binding-it-to-the-requested-subject"
f = m.fit
paired = isolated(old)
paired.study = m.study
audit = isolated(old.prior.first.tools)
audit.study, audit.fit = m.sessions, m.model
crossed = isolated(prior)
crossed.replicate, crossed.f = month, f


def milestones():
    for c in f.CUTS:
        yield f.marker(c)
        yield shift.marker(c)
        yield pool.marker(c)
        yield local.marker(c)
        yield month.marker(c)
        yield m.trial.marker(c)
        yield m.sessions.engine.marker(c)
        for p in old.prior.first.tools.PANELS:
            yield m.sessions.test.marker(c, p)


def tables(c, doc):
    body = read(f.prior.old.time.cap.export.READY)["data"]["files"][c]["bytes"]
    before = f.head(c, f.BASE).stat().st_size
    sizes = []
    for a in f.ORDER[:-1]:
        n = f.head(c, a).stat().st_size
        k = (0 if a in (f.BASE, f.FREEZE) else f.N) + (
            f.d.D if a in (f.BASE, f.FREEZE, f.READ, f.COPY) else 0
        )
        sizes.append(row(a, k, n, body + n, before - n))
    positions = []
    for a in (f.BASE, *f.MAPS, f.SHIFT):
        for order, v in zip(
            ("Train", "Initial", "Reordered"), doc["locations"][a], strict=True
        ):
            positions.append(row(a, order, *v))
    return [
        f"**{c}**. Count only the coefficients used to locate the date. Total bytes include the whole deployment. Negative savings indicate growth.",
        "",
        *table("Write/Coefficients/Head bytes/Total bytes/Bytes saved", sizes, 1),
        "The requested card is present in 768 training and 192 histories per evaluation order. Half contain the wrong observation month. Target requires the actual location in the requested card, even if two dates have identical digits. Other counts selections of the distractor card. Mismatch and Equal split Target by whether the observation month matches.",
        "",
        *table("Locator/Order/Target/Other/Mismatch/Equal", positions, 2),
    ]


def replies(c):
    out = paired.replies(c)
    out[0] = (
        "Each order contains 384 supplied histories. First counts correct opening actions. Exact requires correct text and termination. Gained and Lost count changes in retained teacher successes relative to Match. The earlier Match baseline and its rollback agreed, and all comparison traces repeated. Copy-only edits preserved opening tokens. Changing how the date was read left continuations identical whenever both the starting token and the copying policy matched."
    )
    return out


def field_order(doc):
    return [
        "**Does the date locator follow a change of field order?** [Protocol](ACTIVATIONS.md#does-the-date-locator-follow-a-change-of-field-order).",
        "",
        '<a id="does-the-date-locator-follow-a-change-of-field-order"></a>',
        "",
        "Each row covers 192 cases with a requested card. Before and After count positions on that card before and after moving the catalog number ahead of the month. Both requires the correct position in both layouts. Old slot counts choices at the former date position after the change. Mismatch and Equal split After by whether the observation date was wrong. All weights were held fixed. These are positions computed from the recorded activations.",
        "",
        *table(
            "Locator/Order/Before/After/Both/Gained/Lost/Old slot/Mismatch/Equal",
            [
                row(a, k, *v)
                for a in shift.ARMS
                for k, v in zip(("Initial", "Reordered"), doc[a], strict=True)
            ],
            2,
        ),
    ]


def pooled(doc):
    return [
        "**Can pooling subject matches remove the seven-position shortcut?** [Protocol](ACTIVATIONS.md#can-pooling-subject-matches-remove-the-seven-position-shortcut).",
        "",
        '<a id="can-pooling-subject-matches-remove-the-seven-position-shortcut"></a>',
        "",
        "The same 192 card locations per order. Both requires the correct position on the same question before and after exchanging the fields. Combined uses 28 local features and four pooled name scores. Local and Subject keep only one feature set each. Other trains on the distractor card. The shifted layout informed this comparison. These scores cover recorded activations only.",
        "",
        *table(
            "Locator/Order/Before/After/Both/Gained/Lost/Old slot/Mismatch/Equal",
            [
                row(a, k, *v)
                for a in pool.ORDER
                for k, v in zip(("Initial", "Reordered"), doc["rows"][a], strict=True)
            ],
            2,
        ),
    ]


def states(doc):
    return [
        "**Can the state before a date locate it independently of the year?** [Protocol](ACTIVATIONS.md#can-the-state-before-a-date-locate-it-independently-of-the-year).",
        "",
        '<a id="can-the-state-before-a-date-locate-it-independently-of-the-year"></a>',
        "",
        "Each score uses 28 coordinates at block 12 and four pooled name scores, or a subset in the two single-source controls. Before uses the preceding state. Current includes the first token at the candidate position. First layout and Moved each count positions out of 192 requested cards. Both requires the correct position in each layout for the same question. Subject repeats the previous pooled control.",
        "",
        *table(
            "State/Locator/Order/First layout/Moved/Both/Gained/Lost/Old slot/Mismatch/Equal",
            [
                row(t, a, k, *v)
                for t in local.TIMINGS
                for a in pool.ORDER
                for k, v in zip(
                    ("Initial", "Reordered"), doc[t]["rows"][a], strict=True
                )
            ],
            3,
        ),
    ]


def report():
    cuts = [c for c in f.CUTS if f.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Match uses a single key to select the date. Joint learns how activations at the requested name relate to the location of its date, then uses that location for both the opening comparison and copying. Read changes only the comparison. Copy changes only the copying position. Freeze holds the original position constant as the reply grows. Lag assumes a seven-token distance after the strongest two-token match. Other learns to select the distractor card. Shift displaces Joint by one token.",
        "",
    ]
    anchored = False
    pooling = False
    recorded = False
    for c in cuts:
        out.extend(tables(c, f.checked(c)))
        if shift.marker(c).exists():
            section = field_order(shift.checked(c))
            out.extend(section[4:] if anchored else section)
            anchored = True
        if pool.marker(c).exists():
            section = pooled(pool.checked(c))
            out.extend(section[4:] if pooling else section)
            pooling = True
        if local.marker(c).exists():
            section = states(local.checked(c))
            out.extend(section[4:] if recorded else section)
            recorded = True
        if m.trial.marker(c).exists():
            out.extend(replies(c))
        if month.marker(c).exists():
            out.extend(
                s.replace("relative to Residual", "relative to Match").replace(
                    "The residual baseline reproduced the previous Labels arm",
                    "The earlier Match arm reproduced its replies",
                )
                for s in crossed.transfer(c)
            )
        if m.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Match")
                for line in audit.tools(c)
            )
        panels = [
            p
            for p in old.prior.first.tools.PANELS
            if m.sessions.test.marker(c, p).exists()
        ]
        if panels:
            out.extend(
                [
                    "Unaided checks relative to Match.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [r for p in panels for r in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    return out
