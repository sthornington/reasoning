"""Test whether the response follows subtraction or only the displayed starting values."""

import math
from statistics import mean

import dense_three_cutoff_trial as trial
import dense_three_preference_report as earlier
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

stock, fit = trial.stock, trial.fit
pairs = fit.pairs
TITLE = "**Can the student and teacher follow a change in the amount removed?**"
ANCHOR = "can-the-student-and-teacher-follow-a-change-in-the-amount-removed"


def milestones():
    yield fit.READY
    yield stock.READY
    yield stock.DEST
    for panel in trial.PANELS:
        yield trial.marker(panel, fit.RESET)


def calibration():
    data = fit.teacher
    records = data.teacher().checked()
    qs = data.questions()
    groups = pairs.triples(qs)
    rows = []
    for arm in (data.BASE, data.BIAS, data.ROLE, data.SHAM, data.RESET):
        h = [
            math.tanh(value / 2) * pairs.oriented(q)
            for q, value in zip(qs, records[arm], strict=True)
        ]
        for k, indices in groups.items():
            if len(indices) != 128:
                raise ValueError("Incomplete signed calibration")
            means = [mean(h[g[j]] for g in indices) for j in range(3)]
            rows.append(
                row(
                    arm,
                    k,
                    *(f"{x:.4f}" for x in means),
                    sum(h[a] > 0 > h[c] for a, _, c in indices),
                )
            )
    return [
        "Existing 120B calibration, 768 word-format prompts. Convert the YES minus NO log probability to a signed probability difference between the two responses, reversing sign for less than. Means are grouped by cutoff. Cross counts opposite correct preferences on the 128 matched outer pairs per task. These are preferences before generation. Bias, selection and shuffled are the earlier block 65 interventions.",
        "",
        *table("Teacher/Task/Low/Middle/High/Cross", rows, 2),
    ]


def training():
    if not fit.READY.is_file():
        return []
    stats = fit.checked()["stats"]
    return [
        "Development signals on 2,304 examples. All changes start from Quiet. Midpoint removes the student’s offset between outer cutoffs. Slope transfers the teacher’s sensitivity to the cutoff. Joint-cut combines them. Reverse-cut reverses the slope correction while retaining centering. Guard is the largest change on 1,128 protected commands. After, Target and Error are root mean squares for continuation drift, desired correction and remaining error. The last four columns count correctly signed outer pairs out of 384 per task before and after fitting.",
        "",
        *table(
            "File/Guard/After/Target/Error/Parcel before/Parcel after/Inventory before/Inventory after",
            [
                row(arm, *(f"{v:.5f}" for v in vals[:4]), *vals[4:])
                for arm, vals in stats.items()
            ],
            1,
        ),
    ]


def tally(qs, text, signals):
    if (
        len(qs) != len(text)
        or len(qs) != stock.N
        or (signals is not None and len(signals) != len(qs))
    ):
        raise ValueError("Wrong subtraction panel")
    index = {q.uid: i for i, q in enumerate(qs)}
    by_kind = {k: set() for k in stock.KINDS}
    all_four, removal, all_six = set(), set(), set()
    changed, valid = 0, 0
    shift = []
    for i, q in enumerate(qs):
        if q.kind != stock.SUBTRACT:
            continue
        ids = {k: index[q._replace(kind=k).uid] for k in stock.KINDS}
        for k, j in ids.items():
            if text[j] == qs[j].answer:
                by_kind[k].add(i)
        same = all(i in by_kind[k] for k in stock.EQUIVALENT)
        if same:
            all_four.add(i)
        a, c = ids[stock.LESS], ids[stock.MORE]
        if text[a] in ("YES", "NO") and text[c] in ("YES", "NO"):
            valid += 1
            changed += text[a] != text[c]
        if i in by_kind[stock.LESS] and i in by_kind[stock.MORE]:
            removal.add(i)
            if same:
                all_six.add(i)
        if signals is not None:
            sign = pairs.oriented(q)
            shift.append((sign * signals[a], sign * signals[c]))
    values = [
        *(len(by_kind[k]) for k in stock.EQUIVALENT),
        len(all_four),
        valid,
        changed,
        len(removal),
        len(all_six),
    ]
    return (
        values,
        {"subtract": by_kind[stock.SUBTRACT], "removal": removal, "all six": all_six},
        shift,
    )


def direction(qs, text):
    """Compare 'at least' with 'less than' without changing either operand."""
    index = {q.uid: i for i, q in enumerate(qs)}
    if len(text) != len(qs) or len(index) != len(qs):
        raise ValueError("Missing instruction pair")
    counts = [0] * 5
    both = {k: set() for k in stock.KINDS}
    labels = [("YES", "YES"), ("NO", "NO"), ("YES", "NO"), ("NO", "YES")]
    n = 0
    for i, q in enumerate(qs):
        if q.kind != stock.SUBTRACT or q.direction != 1:
            continue
        n += 1
        for k in stock.KINDS:
            a, b = [index[q._replace(kind=k, direction=d).uid] for d in (1, 0)]
            if qs[a].answer == qs[b].answer:
                raise ValueError("Instruction should reverse the answer")
            pair = text[a], text[b]
            if k == stock.SUBTRACT:
                counts[labels.index(pair) if pair in labels else 4] += 1
            if pair == (qs[a].answer, qs[b].answer):
                both[k].add(i)
    if n * 12 != len(qs) or not n:
        raise ValueError("Expected all six matched forms")
    return [
        n,
        *counts,
        *(len(both[k]) for k in stock.KINDS),
        len(both[stock.LESS] & both[stock.MORE]),
    ]


def instructions(qs, texts):
    return [
        "Flip only the instruction from at least to less than. Each pair must reverse. YY, NN, YN, NY and Invalid describe the responses in that order on ordinary subtraction. The next six columns count pairs with both answers right in each presentation. Joint requires all four answers across the two instructions and the two changed removal amounts.",
        "",
        *table(
            "File/Pairs/YY/NN/YN/NY/Invalid/Parcel/Shelf/Zero/Subtract/Less/More/Joint",
            [row(k, *direction(qs, a)) for k, a in texts.items()],
            1,
        ),
    ]


def assess(qs, outputs):
    totals, signals, overlap = [], [], []
    correct = {}
    for name, (text, h) in outputs.items():
        counts, hits, shift = tally(qs, text, h)
        correct[name] = hits
        totals.append(row(name, *counts))
        if shift:
            signals.append(
                row(
                    name,
                    sum(a > b for a, b in shift),
                    sum(a > 0 > b for a, b in shift),
                    f"{mean(a - b for a, b in shift):.4f}",
                    f"{mean(abs(a - b) for a, b in shift):.4f}",
                )
            )
    if pairs.TEACHER in correct and fit.QUIET in correct:
        for key, ref in correct[pairs.TEACHER].items():
            baseline = correct[fit.QUIET][key] & ref
            for arm, items in correct.items():
                if arm == pairs.TEACHER:
                    continue
                kept = items[key] & ref
                overlap.append(
                    row(
                        arm,
                        key,
                        len(ref),
                        len(kept),
                        len(ref - kept),
                        len(kept - baseline),
                        len(baseline - kept),
                    )
                )
    return [
        "Six presentations of each of 384 cases. Parcel, Shelf, Zero and Subtract preserve the right answer. Four requires all four. Valid and Changed cover both controls where changing one digit of the removed quantity must reverse the answer. Right requires a correct reversal. Six requires every response to be correct.",
        "",
        *table(
            "File/Parcel/Shelf/Zero/Subtract/Four/Valid/Changed/Right/Six", totals, 1
        ),
        "Effect of increasing the amount removed. Positive and Cross count shifts in the expected direction and correct signs at both endpoints, over 384 pairs. Mean and Absolute give signed and absolute changes at layer 13.",
        "",
        *table("File/Positive/Cross/Mean/Absolute", signals, 1),
        *instructions(qs, {name: result[0] for name, result in outputs.items()}),
        *(
            [
                "Paired teacher successes. Changes are against Quiet. Removal requires both controls.",
                "",
                *table("File/Task/Teacher/Kept/Missed/Gained/Lost", overlap, 2),
            ]
            if overlap
            else []
        ),
    ]


def replies():
    if not stock.READY.is_file():
        return []
    lines = [
        "New panel sealed after fitting. Eight scenarios, two requested records, two levels for each quantity, three cutoffs and two comparison directions. The generated answer must be exactly YES or NO after trimming. The teacher and students each have 24 tokens. The 384 related cases are repeated across six presentations.",
        "",
    ]
    outputs = {}
    if stock.DEST.is_file():
        outputs[pairs.TEACHER] = (
            [
                text.strip() if done else ""
                for _, text, _, done in stock.reference().checked()["rows"]
            ],
            None,
        )
    panel = trial.STOCK
    if trial.marker(panel, fit.RESET).is_file():
        s = trial.stage(panel)
        s.checked(panel, fit.RESET)
        for arm in fit.ORDER[:-1]:
            records, h = s.checked(panel, arm)[:2]
            outputs[arm] = (
                [text.strip() if tok[-1] == 2 else "" for tok, text in records],
                h,
            )
        lines.extend(
            ["Restoring Matched reproduced every response and layer 13 signal.", ""]
        )
    return lines + (assess(stock.questions(), outputs) if outputs else [])


def followups():
    lines = []
    if trial.marker(trial.KNOWN, fit.RESET).is_file():
        s = trial.stage(trial.KNOWN)
        s.checked(trial.KNOWN, fit.RESET)
        qs = s.cases.questions()
        outputs = {}
        if stock.prior.DEST.is_file():
            outputs[pairs.TEACHER] = (
                [
                    v.strip() if done else ""
                    for _, v, _, done in stock.prior.reference().checked()["rows"]
                ],
                None,
            )
        for a in fit.ORDER[:-1]:
            rec, h = s.checked(trial.KNOWN, a)[:2]
            outputs[a] = ([v.strip() if tok[-1] == 2 else "" for tok, v in rec], h)
        lines.extend(
            [
                "Earlier numerical cases used to identify the failure. Gains and losses here compare with Matched.",
                "",
                *pairs.tables(qs, outputs),
            ]
        )
    if trial.marker(trial.TOOLS, fit.RESET).is_file():
        r = isolated(earlier.earlier.reference)
        r.trial = trial.stage(trial.TOOLS)
        r.gain = r.trial.gain
        lines.extend(r.tools())
    return lines


def report():
    if not fit.teacher.READY.is_file():
        return []
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        *calibration(),
        *training(),
        *replies(),
        *followups(),
    ]
