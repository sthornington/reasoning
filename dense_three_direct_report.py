"""Equal-budget teacher retention by capability, wording and rule reversal."""

import dense_three_direct_reference as run
import dense_three_drift_transfer as drift
import dense_three_transfer_report as score
import dense_three_translate_trial as compact
from dense_channel_report import table
from followups import row

TITLE = "**How much reasoning survives the same 24-token budget?**"
panel = run.panel
TEACHER = "120B direct"


def milestones():
    yield run.DEST
    yield compact.marker(compact.fit.RESET, compact.TRANSFER)
    yield drift.marker(drift.RESET)
    yield panel.stage().study().teacher().marker(panel.s.TEST)


def teacher_rows(qs):
    teacher = run.reference().checked()["rows"]
    return [
        [q.uid, text.strip() if done else "", n, done, panel.t.DIRECT]
        for q, (_, text, n, done) in zip(qs, teacher, strict=True)
    ]


def responses(qs):
    z = panel.stage().study()
    yield TEACHER, teacher_rows(qs)
    yield "2.98B", z.student().checked(panel.t.REF, panel.t.DIRECT)["rows"]
    if drift.marker(drift.RESET).is_file():
        drift.checked(drift.RESET)
        yield "1.82B", score.bridge.decode(qs, drift.checked(drift.JOINT)[0])
    compact.checked(compact.fit.RESET, panel=compact.TRANSFER)
    for arm in compact.COMPARE[:-1]:
        yield (
            "1.54B " + arm,
            score.bridge.decode(qs, compact.checked(arm, panel=compact.TRANSFER)[0]),
        )
    if z.teacher().marker(panel.s.TEST).is_file():
        yield "120B long", z.teacher().checked(panel.s.TEST)["rows"]


def compare(target, hits, kind, view):
    def select(values):
        chosen = set()
        for item in values:
            prefix, layout, family, num = item[0].split("-")
            if (
                prefix != "repeat"
                or family not in panel.FAMILIES
                or layout not in panel.VIEWS
                or int(num) not in range(8)
            ):
                raise ValueError("Invalid transfer group")
            if (view is None or view == layout) and (kind is None or family == kind):
                chosen.add(item)
        return chosen

    goal, student = select(target), select(hits)
    return len(goal), len(student & goal), len(goal - student), len(student - goal)


def report():
    if (
        not run.DEST.is_file()
        or not compact.marker(compact.fit.RESET, compact.TRANSFER).is_file()
    ):
        return []
    qs = panel.stage().questions()
    rows, retention, detail = [], [], []
    scores = {}
    for name, answers in responses(qs):
        stats, hits = score.bridge.scoring.score(qs, answers, panel.FAMILIES)
        scores[name] = hits
        rows.append(
            row(
                name,
                stats[1],
                stats[2],
                stats[3],
                stats[5],
                stats[6],
                *score.counts(hits["both"])[:4],
            )
        )
    for name, hits in scores.items():
        if name == TEACHER:
            continue
        for k in ("answer", "reversal", "both"):
            retention.append(
                row(name, k, *compare(scores[TEACHER][k], hits[k], None, None))
            )
        for kind in panel.FAMILIES:
            for view in panel.VIEWS:
                detail.append(
                    row(
                        name,
                        kind,
                        view,
                        *compare(scores[TEACHER]["both"], hits["both"], kind, view),
                    )
                )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#how-much-reasoning-survives-the-same-24-token-budget). All direct rows have identical instructions and a 24-token generation limit. The separate 120B long run, when present, allows 768 tokens. The 1,152 prompts share 32 underlying problems. Four requires two opposing rules on two states of the evidence. Twelve requires all three answer conventions in one view. All requires the same four-answer set in every view.",
        "",
        '<a id="how-much-reasoning-survives-the-same-24-token-budget"></a>',
        "",
        *table(
            "Model/Valid/Correct/Reversals/Four/Twelve/Familiar/Words/Structure/All",
            rows,
            1,
        ),
        "Matched successes against 120B direct. Both requires a correct reversal under both rules. Extra counts correct outcomes that the direct teacher missed. They do not cancel losses.",
        "",
        *table("Model/Unit/Teacher/Kept/Missed/Extra", retention, 2),
        "Complete four-answer sets by capability and presentation. Each row has eight underlying problems and 24 sets.",
        "",
        *table("Model/Family/View/Teacher/Kept/Missed/Extra", detail, 3),
    ]
