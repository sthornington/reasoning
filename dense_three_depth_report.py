"""Distinguish training predictions of block importance from physical outcomes."""

import dense_three_boundary as boundary
import dense_three_bridge_report as br
import dense_three_depth_tools as tools
import dense_three_depth_trial as trial
from dense_channel_report import table
from followups import row

f, c, b = trial.f, trial.c, trial.b
TITLE = "**Can we remove later blocks once the premise signal has a direct path?**"


def milestones():
    yield f.READY
    yield trial.marker(trial.RESET)
    yield tools.stage().marker(trial.RESET)


def evidence():
    stage = tools.stage()
    if not stage.marker(trial.RESET).exists():
        return []
    stage.checked(trial.RESET)
    goal = tools.s.source.previous.mm.entry.dense_report.teacher()[1]
    outcomes, rows, hits = {}, [], {}
    for key in tools.ORDER[:-1]:
        scores, seq, doc, sec, _ = stage.checked(key)
        hits[key] = [scores[u] & goal[u] for u in ("search", "reading")]
        values = [
            x
            for a, base in zip(hits[key], hits[trial.ORIGINAL], strict=True)
            for x in (len(a), len(a - base), len(base - a))
        ]
        rows.append(row(key, *values, f"{sec:.2f}"))
        outcomes[key] = br.steps.stages(seq, doc, goal["search"], hits[key][0])
    return [
        "Independent tool use after the physical cuts. Original uses the expanded 2.28B fit. Each turn has 24 tokens. Gains and losses refer to the same 188 searches and 48 readings solved by the teacher. Restoring the original reproduced the exact requests and answers.",
        "",
        *table("File/Search/Gained/Lost/Reading/Gained/Lost/Seconds", rows, 1),
        *br.steps.report(outcomes, trial.ORIGINAL),
    ]


def openings(qs, items):
    allowed = right = later = lost = 0
    for q, (tok, text) in zip(qs, items, strict=True):
        legal = tok[0] in {boundary.LABELS[v] for v in b.t.s.CODES[q.code]}
        hit = tok[0] == boundary.LABELS[q.answer]
        valid = tok[-1] == 2 and br.scoring.response(q, text) != 0
        allowed += legal
        right += hit
        later += legal and not valid
        lost += hit and not valid
    return allowed, right, later, lost


def generated():
    if not trial.marker(trial.RESET).is_file():
        return []
    trial.checked(trial.RESET)
    qs = b.confirm.questions()
    teacher = b.confirm.study().teacher().checked(b.t.s.TEST)["rows"]
    goal = br.scoring.score(qs, teacher, b.t.KINDS)[1]
    answers, costs, losses, shared, family = [], [], [], [], []
    first = []
    groups = [sorted({q.group for q in qs if q.kind == k}) for k in b.t.KINDS]
    found = {}
    for key in trial.ORDER[:-1]:
        items, sec, rss = trial.checked(key)
        valid, timeout, hits = br.score(qs, br.decode(qs, items), None)
        first.append(row(key, *openings(qs, items)))
        answers.append(
            row(key, valid, timeout, *(len(hits[u]) for u in br.scoring.UNITS))
        )
        held = {u: hits[u] & goal[u] for u in br.scoring.UNITS}
        found[key] = held
        shared.append(row(key, *(len(held[u]) for u in br.scoring.UNITS)))
        family.append(
            row(key, *(sum(g in grp for g, _ in held["both"]) for grp in groups))
        )
        gpu, total = br.memory(
            trial.marker(key).with_suffix(".log").read_text(errors="replace")
        )
        n, ref, _, _ = trial.deployment(key)
        count = len(items) + len(b.d.source.repeats(len(items)))
        costs.append(
            row(
                key,
                26 - n,
                f"{ref['parameters'] + c.w.W:,}",
                f"{ref['bytes'] + b.VECTOR.size:,}",
                f"{1000 * sec / count:.2f}",
                f"{rss:.1f}",
                f"{gpu:.2f}",
                f"{total:.2f}",
            )
        )
    for k in f.COUNTS:
        key = "keep" + str(k)
        for base in (trial.ORIGINAL, "cost" + str(k), "zero" + str(k)):
            for u in br.scoring.UNITS[:3]:
                left, right = found[base][u], found[key][u]
                stat = c.m.grouped.describe(
                    c.m.grouped.change(groups, left, right, goal[u])
                )
                losses.append(
                    row(
                        key,
                        base,
                        "four" if u == "both" else u,
                        len(right - left),
                        len(left - right),
                        *stat[-3:],
                    )
                )
    return [
        "Independent 24-token answers on the same 384 prompts. Original uses the expanded teacher fit. Zero disables only the direct path on the selected smaller file. Restoring the original reproduced all generated tokens.",
        "",
        *table("File/Valid/Cutoff/Answers/Reversals/Four/Twelve", answers, 1),
        "Correct decisions also reached by the 120B teacher with 768 tokens. Family columns count complete sets of four. The change table counts gains and losses on teacher successes and gives a 95% range from resampling problems within families.",
        "",
        *table("File/Answers/Reversals/Four/Twelve", shared, 1),
        *table("File/" + "/".join(b.t.KINDS), family, 1),
        *table("File/Reference/Measure/Gained/Lost/Net/Low/High", losses, 3),
        "Exploratory opening-token check against the task key. Later invalid counts replies that started with an allowed symbol and ultimately failed the response format. Correct then invalid counts the subset that started with the correct symbol. Only complete replies count in the main comparison.",
        "",
        *table(
            "File/Allowed first/Correct first/Later invalid/Correct then invalid",
            first,
            1,
        ),
        "Storage includes the one-vector connection. Timing includes repeats. Peak resident memory and buffers in MiB are separate measures.",
        "",
        *table(
            "File/Layers/Parameters/Bytes/ms per request/RSS/GPU buffers/All buffers",
            costs,
            1,
        ),
    ]


def report():
    if not f.READY.exists():
        return []
    doc = f.checked()
    rows = []
    for key in f.ARMS:
        rec = doc[key]
        ref = rec["ref"]
        rows.append(
            row(
                key,
                ", ".join(map(str, rec["drop"])),
                f"{ref['parameters'] + c.w.W:,}",
                f"{ref['bytes'] + b.VECTOR.size:,}",
                *(f"{ratio:.4f}" for ratio in rec["ratios"]),
            )
        )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-we-remove-later-blocks-once-the-premise-signal-has-a-direct-path). "
        "Keep minimizes the largest relative change among candidates that have an equal-cost control. Cost maximizes it at the selected size. The ratios measure squared norms of summed updates on the original training states. New states after removal can differ. Layer numbers start at zero.",
        "",
        *table(
            "File/Removed/Parameters/Bytes/Common/Premise/Rule/Interaction/Tool",
            rows,
            2,
        ),
        *generated(),
        *evidence(),
    ]
