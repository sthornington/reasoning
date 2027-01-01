"""Matched outcomes on fresh base, paraphrase and structural questions."""

import dense_three_bridge_report as bridge
import dense_three_transfer as d
from dense_channel_report import table
from followups import row

x, b, t, s = d.x, d.b, d.t, d.s
TITLE = "**Does the new connection follow the rule when the template changes?**"


def milestones():
    yield d.stage().marker(b.RESET)
    yield d.stage().study().teacher().marker(s.TEST)


def by_view(correct, kind=None):
    views = {k: set() for k in d.VIEWS}
    for group, code in correct:
        prefix, view, family, i = group.split("-")
        if (
            prefix != "repeat"
            or view not in views
            or family not in d.FAMILIES
            or int(i) not in range(8)
            or code not in s.CODES
        ):
            raise ValueError("Unknown paired variant")
        if kind is None or kind == family:
            views[view].add((family, i, code))
    return tuple(views.values())


def counts(correct, kind=None):
    a, w, h = by_view(correct, kind)
    return [
        len(a),
        len(w),
        len(h),
        len(a & w & h),
        len(a - w),
        len(w - a),
        len(a - h),
        len(h - a),
    ]


def report():
    z = d.stage()
    if not z.marker(b.RESET).exists():
        return []
    z.checked(b.RESET)
    qs = z.questions()
    records = {"2.98B cached": z.study().student().checked(t.REF, t.DIRECT)["rows"]}
    for key in x.ORDER[:-1]:
        records[key] = bridge.decode(qs, z.checked(key)[0])
    teacher = z.study().teacher()
    if teacher.marker(s.TEST).exists():
        records["120B"] = teacher.checked(s.TEST)["rows"]
    rows, family, shared, totals = [], [], [], []
    results = {}
    for key, answers in records.items():
        raw, hit = bridge.scoring.score(qs, answers, d.FAMILIES)
        totals.append(row(key, raw[1], raw[2], raw[3], raw[5], raw[6]))
        results[key] = hit["both"]
        rows.append(row(key, *counts(hit["both"])))
        for kind in d.FAMILIES:
            family.append(row(key, kind, *counts(hit["both"], kind)[:4]))
    if "120B" in results:
        target = results["120B"]
        goal = set.intersection(*by_view(target))
        combined = set.intersection(*by_view(results[d.c.BOTH])) & goal
        for key, hit in results.items():
            match = counts(hit & target)[:4]
            base = set.intersection(*by_view(hit)) & goal
            shared.append(
                row(
                    key,
                    *match,
                    len(goal - base),
                    len(combined - base),
                    len(base - combined),
                )
            )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-the-new-connection-follow-the-rule-when-the-template-changes). "
        "There are 32 independent problems and 1,152 prompts. All students use 24 tokens. The 120B reference uses 768. Each problem has three versions and three answer conventions.",
        "",
        *table("File/Valid/Correct/Reversals/Four/Twelve", totals, 1),
        "Each view has 96 complete sets, 24 per family. All requires answering the same set of four correctly in all three views. Loss and gain compare the second and third views with Familiar on the same problem and code.",
        "",
        *table(
            "File/Familiar/Words/Structure/All/Lost words/Gained words/Lost structure/Gained structure",
            rows,
            1,
        ),
        *table("File/Family/Familiar/Words/Structure/All", family, 2),
        *(
            [
                "Teacher successes retained. The last three columns use sets solved in all three views. Missed counts teacher successes absent from that row. Gains and losses compare the combined fit with that row on the teacher's successes.",
                "",
                *table(
                    "File/Familiar/Words/Structure/All/Missed/Gained/Lost", shared, 1
                ),
            ]
            if shared
            else []
        ),
    ]
