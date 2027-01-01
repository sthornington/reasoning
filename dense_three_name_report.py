"""Evaluate name and number effects on matched queries, with both stable and switch counts."""

from statistics import mean

import dense_three_name_effect as trial
import dense_three_name_teacher as teacher
import dense_three_tail_report as prior
from dense_channel_report import table
from followups import row

TITLE = "**Does changing the requested name cause too many reversals?**"
ANCHOR = "does-changing-the-requested-name-cause-too-many-reversals"
score = prior.score
fit = prior.fit


def milestones():
    yield trial.marker(trial.RESET)
    yield teacher.READY


def effects(qs, signal):
    parts = trial.decomposition(qs, signal)
    out = {}
    for q, (bias, role, _) in zip(qs, parts, strict=True):
        if q.query or q.left != 1 or q.right != 0:
            continue
        sign = (2 * q.direction - 1) * (-1 if q.code == "ba" else 1)
        out.setdefault((q.kind, q.limit), []).append((abs(bias), sign * role))
    return out


def profiles(panel):
    z = trial.prior.stage(panel)
    z.checked(panel, fit.RESET)
    qs = z.cases.questions()
    rows = []
    for arm in (fit.BASE, fit.QUIET, fit.BOOST):
        for (family, limit), values in effects(qs, z.checked(panel, arm)[1]).items():
            if len(values) != 48:
                raise ValueError("Missing signal group")
            a, b = zip(*values, strict=True)
            rows.append(
                row(
                    arm,
                    family,
                    ("low", "middle", "high")[limit],
                    f"{mean(a):.4f}",
                    f"{mean(b):.4f}",
                    sum(e > 0 for e in b),
                    sum(e > v for v, e in values),
                )
            )
    return table("File/Task/Threshold/Name/Selection/Positive/Exceeds name", rows, 3)


def replay():
    if not trial.marker(trial.RESET).exists():
        return []
    trial.stage(trial.RESET).checked(trial.PANEL, trial.RESET)
    qs = trial.prior.fresh.questions()
    replies = {
        trial.MODEL: trial.source()[0],
        **{a: trial.stage(a).checked(trial.PANEL, a)[0] for a in trial.ORDER[:-1]},
    }
    scores = {a: prior.counts(qs, v) for a, v in replies.items()}
    ref = score.comparisons(
        qs,
        [
            text if done else ""
            for _, text, _, done in trial.prior.fresh.reference().checked()["rows"]
        ],
    )
    rows = []
    for a, stats in scores.items():
        for kind, v in stats.items():
            base = scores[trial.MODEL][kind]
            akeys = prior.hits(v, "answer")
            totals = prior.query_totals(base, v, ref[kind])
            rows.append(
                row(
                    a,
                    kind,
                    len(akeys),
                    len(prior.hits(v, score.QUERY)),
                    len(prior.hits(v, score.SAME)),
                    len(prior.hits(v, score.EIGHT)),
                    *totals[4:],
                )
            )
    return [
        "First-step causal replay on the second draw. Only Boost answers independently. Debiased removes the name preference, No selection removes the name by quantity interaction and Both removes the two together. Permuted subtracts a preference from a different scenario. All 2,304 untreated replies and signals repeated on restoration.",
        "",
        "Right, Switch, Stable and Eight cover all problems. Kept counts name pairs shared with the teacher. Gained, Lost and Net compare teacher pairs to Boost. Low and High resample eight scenarios per family.",
        "",
        *table(
            "File/Task/Right/Switch/Stable/Eight/Kept/Gained/Lost/Net/Low/High", rows, 2
        ),
    ]


def stability(qs, data):
    """Exclude any disagreement or tie between untreated margins on the same item."""
    before, after = data[teacher.BASE], data[teacher.RESET]
    if any(len(col) != len(qs) for col in data.values()):
        raise ValueError("Incomplete teacher comparison")
    rows = []
    for kind in score.cases.FAMILIES:
        for part in ("switch", "stable"):
            items = [
                i
                for i, q in enumerate(qs)
                if q.kind == kind
                and ((q.left != q.right and q.limit == 1) == (part == "switch"))
            ]
            keep = [i for i in items if before[i] * after[i] > 0]
            signs = [1 if q.answer == "YES" else -1 for q in qs]
            for a in (teacher.BIAS, teacher.ROLE, teacher.SHAM):
                y = data[a]
                rows.append(
                    [
                        kind,
                        part,
                        a,
                        len(items),
                        len(keep),
                        sum(signs[i] * before[i] > 0 for i in keep),
                        sum(signs[i] * y[i] > 0 for i in keep),
                        sum(
                            signs[i] * before[i] < 0 and signs[i] * y[i] > 0
                            for i in keep
                        ),
                        sum(
                            signs[i] * before[i] > 0 and signs[i] * y[i] <= 0
                            for i in keep
                        ),
                        sum(
                            qs[i].left == qs[i].right and y[i] * before[i] < 0
                            for i in keep
                        ),
                    ]
                )
    return rows


def teacher_report():
    if not teacher.READY.exists():
        return []
    qs = teacher.questions()
    data = teacher.teacher().checked()
    reference = [
        (a + b) / 2
        for a, b in zip(data[teacher.BASE], data[teacher.RESET], strict=True)
    ]
    drift = max(
        abs(a - b) for a, b in zip(data[teacher.BASE], data[teacher.RESET], strict=True)
    )
    rows = []
    for a, scores in data.items():
        for (kind, limit), values in effects(qs, scores).items():
            if len(values) != 16:
                raise ValueError("Missing teacher contrasts")
            sub = [i for i, q in enumerate(qs) if q.kind == kind and q.limit == limit]
            rows.append(
                row(
                    a,
                    kind,
                    limit,
                    f"{mean(b for b, _ in values):.3f}",
                    f"{mean(r for _, r in values):.3f}",
                    sum(
                        (scores[i] > 0) == (qs[i].answer == "YES") and scores[i] != 0
                        for i in sub
                    ),
                    sum(scores[i] * reference[i] < 0 for i in sub),
                )
            )
    return [
        f"Development prompts only. In the 120B model, subtract a measured component from the final prompt state at block 65. Name and Selection use the YES minus NO log probability. Right counts correct forced choices of 128. Flip measures a sign change from the average of the original and replay. Largest replay drift was {drift:.5f}. Thresholds 0, 1 and 2 are low, middle and high.",
        "",
        *table("Treatment/Task/Threshold/Name/Selection/Right/Flip", rows, 3),
        "Single prompts in the same calibration. Keep requires two untreated preferences of the same sign without a tie. Switch means the correct response depends on the requested name. Before, After, Gained and Lost count individual answers among the kept prompts. Inactive counts sign changes where both records have the same high or low condition. Selection and Shuffled make no intervention there, so changes give a check on numerical variability.",
        "",
        *table(
            "Task/Type/Edit/Total/Keep/Before/After/Gained/Lost/Inactive",
            [row(*v) for v in stability(qs, data)],
            3,
        ),
    ]


def report():
    if (
        not fit.READY.exists()
        or not trial.prior.marker(trial.PANEL, fit.RESET).exists()
    ):
        return []
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Name is the mean absolute effect of changing which record is requested, averaging over quantities within each group of eight first-token signals. Selection is the signed interaction with the difference between high and low values, aligned to the rule and answer code. Positive counts positive interactions of 48. Exceeds name counts those larger than the absolute preference. Only at the middle threshold should the answer depend on record selection. These are measurements of the student before any intervention.",
        "",
        "Earlier questions.",
        "",
        *profiles(trial.prior.CROSS),
        "Second draw.",
        "",
        *profiles(trial.PANEL),
        *replay(),
        *teacher_report(),
    ]
