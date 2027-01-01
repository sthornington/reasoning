"""Threshold effects paired by exact numbers, instructions and requested names."""

from collections import defaultdict
from statistics import mean, median

import dense_three_preference_trial as prior
import dense_three_selection_trial as transferred
from dense_channel_report import table
from followups import row

TITLE = "**Does the student change its answer when the cutoff crosses both records?**"
ANCHOR = "does-the-student-change-its-answer-when-the-cutoff-crosses-both-records"
TEACHER = "120B"
KINDS = ("parcel", "inventory")


def milestones():
    yield prior.marker(prior.NEW, prior.fit.RESET)
    yield prior.fresh.DEST
    yield transferred.marker(transferred.NEW, transferred.fit.RESET)


def triples(qs, *, verify_answers=True):
    groups = defaultdict(dict)
    for i, q in enumerate(qs):
        key = q._replace(limit=-1).uid
        if q.limit in groups[key] or q.kind not in KINDS:
            raise ValueError("Unexpected or duplicated measurement")
        groups[key][q.limit] = i
    by = {k: [] for k in KINDS}
    for g in groups.values():
        if set(g) != {0, 1, 2}:
            raise ValueError("Missing threshold")
        lo, m, hi = (g[j] for j in range(3))
        a, b, c = (qs[i] for i in (lo, m, hi))
        if verify_answers and (
            a.answer == c.answer or b.answer not in (a.answer, c.answer)
        ):
            raise ValueError("Invalid threshold targets")
        by[a.kind].append((lo, m, hi))
    return by


def oriented(q):
    return (2 * q.direction - 1) * (-1 if q.code == "ba" else 1)


def measure(qs, group, text, signals=None):
    if len(qs) != len(text) or (signals is not None and len(qs) != len(signals)):
        raise ValueError("Mismatched replies")
    solved = set()
    all_three = set()
    valid = flip = opposite = 0
    gap = []
    z = 0
    for i, j, k in group:
        a, b = qs[i].answer, qs[k].answer
        if text[i] in (a, b) and text[k] in (a, b):
            valid += 1
            flip += text[i] != text[k]
            opposite += (text[i], text[k]) == (b, a)
            if (text[i], text[k]) == (a, b):
                solved.add(i)
                if text[j] == qs[j].answer:
                    all_three.add(i)
        if signals is not None:
            u, v = oriented(qs[i]) * signals[i], oriented(qs[k]) * signals[k]
            gap.append(u - v)
            z += u > 0 > v
    if len(solved) + opposite != flip:
        raise ValueError("Unclassified transition")
    metrics = [valid, flip, len(solved), opposite, len(all_three)]
    activation = (
        []
        if not gap
        else [
            sum(x > 0 for x in gap),
            z,
            mean(gap),
            median(gap),
            mean(abs(x) for x in gap),
        ]
    )
    return metrics, activation, solved, all_three


def get_results():
    s = prior.stage(prior.NEW)
    s.checked(prior.NEW, prior.fit.RESET)
    qs = s.cases.questions()
    outputs = {}
    if prior.fresh.DEST.is_file():
        outputs[TEACHER] = (
            [
                a.strip() if done else ""
                for _, a, _, done in prior.fresh.reference().checked()["rows"]
            ],
            None,
        )
    models = [(s, prior.fit.ORDER[:-1])]
    if transferred.marker(transferred.NEW, transferred.fit.RESET).is_file():
        updated = transferred.stage(transferred.NEW)
        updated.checked(transferred.NEW, transferred.fit.RESET)
        if updated.cases.questions() != qs:
            raise ValueError("Changed numerical cases")
        models.append((updated, transferred.fit.EDITS))
    for engine, arms in models:
        for arm in arms:
            if arm in outputs:
                raise ValueError("Duplicate file")
            records, h = engine.checked(prior.NEW, arm)[:2]
            outputs[arm] = (
                [text.strip() if tok[-1] == 2 else "" for tok, text in records],
                h,
            )
    return qs, outputs


def tables(qs, outputs):
    rows, signals, shared = [], [], []
    for kind, group in triples(qs).items():
        if len(group) != 384:
            raise ValueError("Incomplete threshold triplets")
        scores = {name: measure(qs, group, *pair) for name, pair in outputs.items()}
        for arm, (vals, act, hits, full) in scores.items():
            rows.append(row(arm, kind, *vals))
            if act:
                signals.append(row(arm, kind, *act[:2], *(f"{v:.4f}" for v in act[2:])))
            if TEACHER in scores and arm != TEACHER:
                amounts = []
                for j, v in enumerate((hits, full), 2):
                    right = scores[TEACHER][j]
                    old = scores[prior.fit.BASE][j] & right
                    now = v & right
                    amounts.extend(
                        (len(now), len(right - now), len(now - old), len(old - now))
                    )
                shared.append(row(arm, kind, *amounts))
    return [
        "Same subject, quantities, instruction and answer code. Only the cutoff changes. In each family 384 outer pairs have opposite correct answers. Valid requires two permitted replies. Changed counts a reversal in either direction. Right and Wrong split these reversals by correctness. Three also requires the correct middle answer.",
        "",
        *table("File/Task/Valid/Changed/Right/Wrong/Three", rows, 2),
        "Layer 13 signal. Positive counts shifts toward the required change. Cross requires the correct sign at both extremes. Mean and Median are signed differences, Absolute uses magnitudes. Scales may differ between edits. Each family contains eight distinct scenarios.",
        "",
        *table("File/Task/Positive/Cross/Mean/Median/Absolute", signals, 2),
        *(
            [
                "Teacher successes. Gains and losses compare each file with Matched on the same pairs and triplets.",
                "",
                *table(
                    "File/Task/Pair/Missed/Gain/Loss/Three/Missed/Gain/Loss", shared, 2
                ),
            ]
            if shared
            else []
        ),
    ]


def report():
    if not prior.marker(prior.NEW, prior.fit.RESET).is_file():
        return []
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        *tables(*get_results()),
    ]
