"""Distinguish a missed change in reachability from reversing the relation or failing to reply."""

from collections import Counter

import dense_three_detour_report as study
from dense_channel_report import table
from followups import row

data, trial = study.data, study.trial
PATTERNS = ((-1, 1), (1, -1), (1, 1), (-1, -1))
TITLE = "**How often did the model ignore a changed route?**"
ANCHOR = "how-often-did-the-model-ignore-a-changed-route"


def milestones():
    yield from study.milestones()


def breakdown(qs, answers):
    scores = study.cross.measure(qs, answers)[0]
    values = {}
    for key, i in data.pairs(qs).items():
        _, _, _, _, _, rule, _ = key
        _, text, _, done, *_ = answers[i]
        ans = study.cross.prev.score.response(qs[i], text) if done else 0
        values[key] = ans * (2 * rule - 1)
    counts = {k: Counter() for k in data.KINDS}
    for (kind, n, a, b, query, rule, code), x in values.items():
        if (a, b)[query]:
            continue
        other = kind, n, a + 1 - query, b + query, query, rule, code
        counts[kind][x, values[other]] += 1
    result = {}
    for k, c in counts.items():
        cells = [c[p] for p in PATTERNS]
        missing = c.total() - sum(cells)
        right = len(study.subset(scores["answer"], k))
        if (
            c.total() != 192
            or cells[0] != len(study.subset(scores["flip"], k))
            or not 0 <= right - (cells[0] * 2 + sum(cells[2:])) <= missing
        ):
            raise ValueError("Paired route outcomes disagree with correctness")
        result[k] = [*cells, missing]
    return result


def formats(qs, records):
    counts = {k: Counter() for k in data.KINDS}
    for q, (uid, text, _, done, *_) in zip(qs, records, strict=True):
        if uid != q.uid:
            raise ValueError("Mismatched cases")
        if done and study.cross.prev.score.response(q, text):
            label = "word" if q.code == "word" else "letter"
        elif done and text.strip().upper() in {"YES", "NO", "A", "B"}:
            label = "wrong"
        else:
            label = "other"
        counts[q.kind][label] += 1
    return {
        k: [v[a] for a in ("word", "letter", "wrong", "other")]
        for k, v in counts.items()
    }


def report():
    if not data.DEST.exists():
        return []
    rows, codes = [], []
    qs = data.questions()
    branches = {"direct": data.reference().checked()["rows"]}
    engine = trial.deliberation()
    ids = [q.uid for q in engine.prompts(trial.slower.EXAM)]
    if trial.DEST.exists():
        branches["long"] = engine.checked(trial.slower.EXAM)["rows"]
    for name, records in branches.items():
        if ids != [r[0] for r in records]:
            raise ValueError("Wrong teacher order")
        outputs = [
            [q.uid, s, n, done, None]
            for q, (_, s, n, done, *_) in zip(qs, records, strict=True)
        ]
        for p in data.PANELS:
            sl = data.section(p)
            for k, counts in breakdown(qs[sl], outputs[sl]).items():
                rows.append(row("120B", name, p, k, *counts))
            for k, nums in formats(qs[sl], outputs[sl]).items():
                codes.append(row("120B", name, p, k, *nums))
    for c in study.fit.CUTS:
        for p in data.PANELS:
            if not trial.marker(p, c, trial.RESET).exists():
                continue
            trial.verify(p, c)
            z = trial.stage(p, c)
            questions = qs[data.section(p)]
            for a in trial.ORDER[:-1]:
                raw = z.checked(p, a)[0]
                replies = study.earlier.paired.transfer.prev.direct.score.bridge.decode(
                    questions, raw
                )
                for k, counts in breakdown(questions, replies).items():
                    rows.append(row(c, a, p, k, *counts))
                for k, nums in formats(questions, replies).items():
                    codes.append(row(c, a, p, k, *nums))
    return [
        TITLE,
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Each row partitions 192 pairs in which changing links changes the correct decision. Decode the response using the requested rule and answer code. Correct switches from unreachable to reachable. Reversed switches in the opposite direction. Open and Closed give the same verdict on both. Incomplete means at least one answer was unfinished or invalid. Only students with a verified rollback appear.",
        "",
        *table(
            "Model/Edit/Panel/Task/Correct/Reversed/Open/Closed/Incomplete", rows, 4
        ),
        "Each row below partitions 384 single replies. Words and Letters count responses in the requested alphabet out of 128 and 256 respectively, regardless of correctness. Wrong alphabet counts a recognizable reply in the other format. Other includes unfinished or unrecognized replies.",
        "",
        *table("Model/Edit/Panel/Task/Words/Letters/Wrong alphabet/Other", codes, 4),
    ]
