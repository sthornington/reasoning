"""Compare matched threshold reversals under a change of field layout."""

import dense_three_numeric_layout as moved
import dense_three_subject_generation_report as fields
from dense_channel_report import table
from followups import row

f = moved.fit
TITLE = "**Can the student still finish after the card ID moves?**"
ANCHOR = "can-the-student-still-finish-after-the-card-id-moves"


def milestones():
    for c in f.f.CUTS:
        yield moved.trial.marker(c)


def opposite(qs):
    if len(qs) != 768:
        raise ValueError("Wrong study size")
    pairs = []
    for i in range(768):
        if i % 16 not in (6, 7):
            continue
        x, y = qs[i], qs[i + 8]
        line = x["user"].splitlines()[0]
        lo, hi = x["gold"].split(), y["gold"].split()
        if (
            x["system"] != y["system"]
            or x["user"].splitlines()[1:] != y["user"].splitlines()[1:]
            or line[:-4] != y["user"].splitlines()[0][:-4]
            or lo[1:] != hi[1:]
            or {lo[0], hi[0]} != {"YES", "NO"}
            or not float(line[-4:-1])
            > float(lo[2])
            > float(y["user"].splitlines()[0][-4:-1])
        ):
            raise ValueError("Not a single threshold reversal")
        pairs.append((i, i + 8))
    return pairs


def paired(answers, pairs):
    return {i for i, j in pairs if i in answers and j in answers}


def changes(qs, records, target, baseline=f.BASE):
    pairs = opposite(qs)
    ref = paired(target, pairs)
    rows = []
    for a, raw in records.items():
        if len(raw) != len(qs):
            raise ValueError("Changed record count")
        starts = {
            i
            for i, (ids, _) in enumerate(raw)
            if ids[0] == (57445 if qs[i]["gold"].startswith("YES ") else 14089)
        }
        exact = fields.r.first.outcomes(qs, [(txt, ids[-1] == 2) for ids, txt in raw])[
            1
        ]
        hits = paired(exact, pairs)
        if a == baseline:
            base = hits
        rows.append(
            row(
                a,
                len(paired(starts, pairs)),
                *fields.r.first.tools.prior.retention(base, hits, ref),
            )
        )
    return rows


def teacher():
    qs, targets, _ = fields.r.teacher()
    if qs[0] + qs[1] != moved.data.source():
        raise ValueError("Wrong teacher history")
    ref = {i + 384 * k for k, group in enumerate(targets) for i in group[1]}
    return qs[0] + qs[1], ref


def thresholds(c):
    qs, ref = teacher()
    p = moved.parent
    z = p.trial.stage(c)
    answers = {a: z.checked(p.PANEL, a)[0] for a in f.ORDER[:-1]}
    return [
        "Threshold reversals on the original layout. Each of 96 pairs changes only the cutoff across the same observation. Signs requires both opening verdicts. Exact requires both complete replies. Teacher also requires both. Gains and losses compare with Both-off.",
        "",
        *table(
            "Write/Signs/Exact/Teacher/Kept/Missed/Gained/Lost",
            changes(qs, answers, ref),
            1,
        ),
    ]


def layout(c):
    original, teacher_hits = teacher()
    altered = moved.data.exam()
    coach = moved.panels.teacher().checked()["rows"]
    ref = fields.r.first.outcomes(altered, [(txt, done) for _, txt, _, done in coach])[
        1
    ]
    target = teacher_hits & ref
    raw = moved.verify(c)
    qs = original + altered
    verdicts = {
        i for i, q in enumerate(original) if q["gold"].startswith(("YES ", "NO "))
    }
    yes = {i for i in verdicts if original[i]["gold"].startswith("YES ")}
    out = []
    for a in f.ORDER[:-1]:
        exact = fields.outcome(qs, [(txt, ids[-1] == 2) for ids, txt in raw[a]])[1]
        good = fields.both(exact, 768)
        if a == f.BASE:
            first = good
        for group, mask in (
            ("All", set(range(768))),
            ("Verdict", verdicts),
            ("YES", yes),
            ("NO", verdicts - yes),
        ):
            out.append(
                row(
                    group,
                    a,
                    *fields.r.first.tools.prior.retention(
                        first & mask, good & mask, target & mask
                    ),
                )
            )
    return [
        f"**{c}**. Require exact replies on both field layouts. Of 768 histories, 192 require a verdict, half YES and half NO. Teacher successes require both layouts. Gains and losses compare with Both-off.",
        "",
        *table("Subset/Write/Both/Teacher/Kept/Missed/Gained/Lost", out, 2),
        "Threshold reversals on the moved layout. All 96 pairs keep the evidence fixed. Both openings must have the correct sign for Signs. Exact requires both complete replies.",
        "",
        *table(
            "Write/Signs/Exact/Teacher/Kept/Missed/Gained/Lost",
            changes(altered, {a: raw[a][768:] for a in f.ORDER[:-1]}, ref),
            1,
        ),
    ]


def report():
    cuts = [c for c in f.f.CUTS if moved.trial.marker(c).exists()]
    if not cuts:
        return []
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        *[line for c in cuts for line in layout(c)],
    ]
