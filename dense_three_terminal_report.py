"""Disentangle obtaining evidence, choosing an answer, locating a record and copying."""

from collections import Counter

import dense_three_identifier_report as earlier
import dense_three_terminal_access as study
from dense_channel_report import table
from followups import row

TITLE = "**Would the original student use the evidence that only the edited student found?**"
ANCHOR = (
    "would-the-original-student-use-the-evidence-that-only-the-edited-student-found"
)


def milestones():
    yield study.marker(study.HEADS[-1])


def sections(rows):
    shared, added, dropped = set(), set(), set()
    for i, r in enumerate(rows):
        if r.original is not None and r.edited is not None:
            shared.add(i)
        elif r.edited is not None:
            added.add(i)
        elif r.original is not None:
            dropped.add(i)
        else:
            raise ValueError("No autonomous evidence")
    return {
        "Shared": shared,
        "New": added,
        "Dropped": dropped,
        "Union": shared | added | dropped,
    }


def assess(rows, heads):
    groups = sections(rows)
    outputs = {}
    for file in study.HEADS:
        outputs[file] = {}
        for arm, replies in heads[file].items():
            outputs[file][arm] = [
                earlier.fields(case, (reply, ()))
                for case, reply in zip(rows, replies, strict=True)
            ]
    comparisons = []
    tests = []
    components = []
    for label, ids in groups.items():
        a, b = study.HEADS
        hits = [
            {i for i in ids if outputs[name][study.FREE][i].get("correct")}
            for name in study.HEADS
        ]
        changed = sum(heads[a][study.FREE][i] != heads[b][study.FREE][i] for i in ids)
        comparisons.append(
            row(
                label,
                len(ids),
                changed,
                len(hits[0]),
                len(hits[1]),
                len(hits[1] - hits[0]),
                len(hits[0] - hits[1]),
            )
        )
        if label != "Union":
            continue
        for name in study.HEADS:
            scores = outputs[name]
            sets = {
                key: {i for i in ids if scores[key][i].get("correct")}
                for key in study.ORDER[:-1]
            }
            for arm in study.ORDER[:-1]:
                stats = Counter()
                for item in scores[arm]:
                    stats.update(item)
                picked = sum(
                    heads[name][arm][i][0][0]
                    == (57445 if rows[i].verdict == "YES" else 14089)
                    for i in ids
                )
                tests.append(
                    row(
                        name,
                        arm,
                        picked,
                        *(
                            stats[k]
                            for k in ("parsed", "verdict", "card", "number", "correct")
                        ),
                        len(sets[arm] - sets[study.FREE]),
                        len(sets[study.FREE] - sets[arm]),
                    )
                )
            # A verdict is compared even when the later fields fail to parse.
            verdict = {
                i
                for i in ids
                if heads[name][study.BOTH][i][0][0]
                == (57445 if rows[i].verdict == "YES" else 14089)
            }
            measurement = {i for i in ids if scores[study.BOTH][i].get("number")}
            components.append(
                row(
                    name,
                    len(verdict & measurement),
                    len(verdict - measurement),
                    len(measurement - verdict),
                    len(ids - (verdict | measurement)),
                )
            )
    return [
        "Replaying both files with the same supplied evidence after the last required lookup. Shared searches reached this point on both files. New searches reached it on Combined only. Dropped searches reached it on Matched only. Changed compares full generated replies. Gained and Lost compare correct answers.",
        "",
        *table("Searches/Count/Changed/Matched/Combined/Gained/Lost", comparisons, 1),
        "Diagnostic help on the union. First activates only the verdict role. Steps supplies the sequence of roles through stop. Address redirects only the identifier pointer. Both gives Steps and the correct address. Decoy gives Steps and another record. Hold uses Steps and freezes the student’s initial location. No intervention supplies the verdict or the measurement. Start counts correct verdict tokens even on invalid replies. Other fields require a parsed answer. Gains and losses are against the same file without help.",
        "",
        *table(
            "File/Condition/Start/Parsed/Verdict/Card/Value/All/Gained/Lost", tests, 2
        ),
        "With both aids, separate correct first verdicts from correctly reported measurements. An invalid reply counts as missing the measurement. Restoration reproduced the free replies, including the earlier autonomous responses wherever available.",
        "",
        *table("File/Both correct/Verdict alone/Value alone/Neither", components, 1),
        "All figures here use supplied histories and do not change independent search scores.",
        "",
    ]


def report():
    if not all(study.marker(k).is_file() for k in study.HEADS):
        return []
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        *assess(study.cases(), {k: study.checked(k) for k in study.HEADS}),
    ]
