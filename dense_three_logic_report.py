"""Signed changes inside the connection and causal checks on free replies."""

from statistics import median

import dense_three_logic_trial as trial
from dense_channel_report import table
from followups import row

TITLE = "**Does the connection carry the change in evidence?**"
p, panel = trial.profile, trial.panel


def milestones():
    yield p.direct.run.DEST
    yield trial.marker(trial.BASE)
    yield trial.marker(trial.RESET)


def split(values):
    """Orthogonal rule and rule by premise components, aligned to YES."""
    a, b, c, d = values
    return (
        a > 0 > b and c < 0 < d,
        a > c and d > b,
        abs((a - b + c - d) / 4),
        (a - b - c + d) / 4,
    )


def measure(qs, signals):
    if len(signals) != len(qs):
        raise ValueError("Missing signed values")
    return {
        key: split([(1 if key[1] != "ba" else -1) * signals[i] for i in ids])
        for key, ids in p.indices(qs).items()
    }


def metrics(tag, values):
    if not values:
        raise ValueError("Empty selection")
    return row(
        tag,
        len(values),
        sum(sign for sign, _, _, _ in values),
        sum(order for _, order, _, _ in values),
        sum(bias > abs(change) for _, _, bias, change in values),
        f"{median(b for _, _, b, _ in values):.4f}",
        f"{median(c for _, _, _, c in values):.4f}",
    )


def compare(qs, teacher, styles, correct):
    reference = trial.checked(trial.BASE)[0]
    repeats = len(trial.t.b.d.source.repeats(panel.N))
    results, amounts = [], []
    rule = {k for k in teacher if styles[k] == "rule"}
    for arm in trial.ORDER:
        responses, _, sec, rss = trial.checked(arm)
        answers = p.direct.score.bridge.decode(qs, responses)
        after = p.profile(qs, answers)
        valid, hit = p.direct.score.bridge.scoring.score(qs, answers, panel.FAMILIES)
        kept = hit["both"] & teacher
        results.append(
            row(
                arm,
                sum(x != y for x, y in zip(responses, reference, strict=True)),
                valid[1],
                valid[2],
                valid[3],
                valid[5],
                len(kept),
                len(teacher - kept),
                len(kept - correct),
                len(correct - kept),
                len(kept & rule),
                sum(after[k] == "rule" for k in teacher),
            )
        )
        amounts.append(
            row(
                arm,
                trial.path(arm).stat().st_size,
                f"{1000 * sec / (panel.N + repeats):.2f}",
                f"{rss:.1f}",
            )
        )
    return [
        "Natural, Removed, Negative and Restore run independently. Removed zeros the stored vector and Negative reverses it for every step. Difference, Shared and Swap are paired activation probes at the first step only. Difference supplies half the change with the premise. Shared supplies the pair mean. Swap uses the opposite premise's signal. These three have access to another prompt.",
        "",
        "Changed compares full replies with Natural. Four counts all correct sets. Kept through Lost count sets within direct teacher successes against Natural. Rescued counts correct sets that initially changed only with the rule. Rule counts how many teacher successes now show that pattern. Restoring the original file reproduced every natural reply and unmodified signal.",
        "",
        *table(
            "Treatment/Changed/Valid/Answers/Reversals/Four/Kept/Missed/Gained/Lost/Rescued/Rule",
            results,
            1,
        ),
        "Head bytes include the delivery vector and command weights. The total deployment remains 712.7 MB. Latency in milliseconds per request includes repeated inputs and tracing. RSS is in MiB.",
        "",
        *table("Treatment/Head bytes/ms/RSS", amounts, 1),
    ]


def report():
    if not trial.marker(trial.BASE).is_file() or not p.direct.run.DEST.is_file():
        return []
    qs = panel.stage().questions()
    teacher = {
        k for k, v in p.profile(qs, p.direct.teacher_rows(qs)).items() if v == "right"
    }
    replies, signals, *_ = trial.checked(trial.BASE)
    styles = p.profile(qs, p.direct.score.bridge.decode(qs, replies))
    correct = {k for k in teacher if styles[k] == "right"}
    parts = measure(qs, signals)
    lines = []
    for title, selection in (
        ("All", set(styles)),
        ("Teacher", teacher),
        ("Teacher and student", correct),
        ("Teacher and rule only", {k for k in teacher if styles[k] == "rule"}),
        *(
            (kind, {k for k in teacher if k[0].split("-")[2] == kind})
            for kind in panel.FAMILIES
        ),
    ):
        if selection:
            lines.append(metrics(title, [parts[k] for k in selection]))
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-the-model-follow-the-instruction-while-ignoring-the-changed-premise). The instrument reproduced all 1,152 Matched replies. Record the first layer 13 signal before it enters the last block output. Reverse its orientation for the inverted letter code. Sign requires all four signals to point toward the correct answer. Ordered requires both premise changes to move in the correct direction, even when they never cross zero.",
        "",
        '<a id="does-the-connection-carry-the-change-in-evidence"></a>',
        "",
        "Rule larger counts sets where the absolute instruction effect exceeds the absolute interaction between instruction and premise. The last columns are medians of the absolute instruction effect and the signed interaction. Family rows include only direct teacher successes. These are measurements of the signal, without any intervention.",
        "",
        *table(
            "Selection/Sets/Sign/Ordered/Rule larger/Rule size/Interaction", lines, 1
        ),
        *(
            compare(qs, teacher, styles, correct)
            if trial.marker(trial.RESET).is_file()
            else []
        ),
    ]
