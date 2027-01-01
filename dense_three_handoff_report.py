"""Attribute individual teacher losses to the observed signal and its first-token effect."""

import dense_three_gap_fresh as fresh
import dense_three_mode_cause as trial
from dense_channel_report import table
from dense_three_boundary import LABELS
from followups import row

prev = trial.base.fit.tx.previous
TITLE = "**Did the first comparison cause the lost teacher answers?**"
ANCHOR = "did-the-first-comparison-cause-the-lost-teacher-answers"


def milestones():
    yield trial.marker(trial.RESET)


def observed(qs, records):
    raw, values, *_ = records
    generated = prev.direct.score.bridge.decode(qs, raw)
    signs = fresh.repair.earlier.previous.gate.signs(qs, values)
    good = {
        i
        for i, (q, (_, text, _, done, _)) in enumerate(zip(qs, generated, strict=True))
        if done and text.upper() == q.answer
    }
    valid = {
        i
        for i, (q, (_, text, _, done, _)) in enumerate(zip(qs, generated, strict=True))
        if done and prev.score.response(q, text)
    }
    first = {i for i, q in enumerate(qs) if raw[i][0][0] == LABELS[q.answer]}
    right = {i for i, q in enumerate(qs) if signs[i] == q.answer}
    return good, valid, first, right


def paired(qs, target, results):
    old = results[trial.LATE]
    new = results[trial.RIDGE]
    lost = (old[0] - new[0]) & target
    gained = (new[0] - old[0]) & target
    rows = []
    for name, ids in (("lost", lost), ("gained", gained)):
        for kind in ("all", *fresh.panel.FAMILIES):
            part = {i for i in ids if kind == "all" or qs[i].kind == kind}
            rows.append(
                row(
                    name,
                    kind,
                    len(part),
                    len(part & old[3] & new[3]),
                    len((part & old[3]) - new[3]),
                    len((part & new[3]) - old[3]),
                    len(part - old[3] - new[3]),
                    len(part & new[2]),
                    len(part & new[1]),
                    len(part & new[0]),
                )
            )
    lines = [
        "Individual answers the 120B teacher got right. Compare Late with Ridge. Both, Earlier, New and Neither track which block 13 signals favored the right answer. First counts a canonical answer token at position one for Ridge. Valid and Right score the entire Ridge reply.",
        "",
        *table("Change/Task/N/Both/Earlier/New/Neither/First/Valid/Right", rows, 2),
    ]
    if trial.BACK not in results:
        return lines
    checks = []
    for name, ids in (
        ("teacher", target),
        ("lost", lost),
        ("gained", gained),
        ("shared", target & old[0] & new[0]),
    ):
        for arm in (trial.LATE, trial.RIDGE, trial.BACK, trial.FORWARD):
            good, valid, first, _ = results[arm]
            checks.append(
                row(
                    name,
                    arm,
                    len(ids),
                    len(ids & first),
                    len(ids & valid),
                    len(ids & good),
                    len((ids & good) - new[0]),
                    len((ids & new[0]) - good),
                )
            )
    return lines + [
        "Back gives Ridge the Late signal. Forward gives Late the Ridge signal. The recipient still computes every prompt token and its own remaining reply. The self swap and reopening Ridge reproduced all 1,152 replies and pre-intervention signals. Gains and losses are relative to Ridge.",
        "",
        *table("Group/File/N/First/Valid/Right/Gained/Lost", checks, 2),
    ]


def report():
    if not trial.base.marker(trial.base.PANEL, trial.base.fit.RESET).exists():
        return []
    qs = fresh.questions()
    ref = fresh.reference().checked()["rows"]
    target = {
        i
        for i, (q, (_, text, _, done)) in enumerate(zip(qs, ref, strict=True))
        if done and text.strip().upper() == q.answer
    }
    results = {a: observed(qs, trial.records(a)) for a in (trial.LATE, trial.RIDGE)}
    if trial.marker(trial.RESET).is_file():
        for a in trial.ORDER:
            results[a] = observed(qs, trial.stage().checked(a, a))
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        *paired(qs, target, results),
    ]
