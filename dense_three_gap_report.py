"""Separate first-token failures from computation errors and late-block dependence."""

from types import SimpleNamespace

import dense_three_budget_report as budget
import dense_three_gap_tools as evidence
import dense_three_transport_report as previous
from dense_action_parent import isolated
from dense_channel_report import table
from dense_three_boundary import LABELS
from followups import row

trial = evidence.trial
cut, first = trial.cut, trial.first
TITLE = "**Can a shorter model still turn its internal comparison into an answer?**"
ANCHOR = "can-a-shorter-model-still-turn-its-internal-comparison-into-an-answer"


def milestones():
    yield cut.READY
    for panel in trial.PANELS:
        yield trial.marker(panel, cut.RESET)
    yield evidence.marker(cut.RESET)


def stages(qs, records, h):
    if len(qs) != len(records) or len(h) != len(records):
        raise ValueError("Mismatched records")
    text = previous.gate.answers(records)
    signs = previous.gate.signs(qs, h)
    for k in sorted({q.kind for q in qs}):
        for weak in (True, False):
            ids = {
                i
                for i, q in enumerate(qs)
                if q.kind == k and (abs(h[i]) < trial.LIMIT) == weak
            }
            correct = {i for i in ids if text[i] == qs[i].answer}
            signal = {i for i in ids if signs[i] == qs[i].answer}
            starts = {i for i in ids if records[i][0][0] == LABELS[qs[i].answer]}
            follows = {i for i in ids if signs[i] and signs[i] == text[i]}
            yield (
                k,
                "weak" if weak else "strong",
                len(ids),
                len(follows),
                len(signal),
                len(signal - correct - starts),
                len((signal & starts) - correct),
                len(correct - signal),
                len(correct),
            )


def observed():
    qs = first.data.trial.stage(first.PANEL).cases.questions()
    first.actual(cut.RESET)
    rows = []
    for arm in (cut.fit.SHORT, cut.FULL):
        records, h = first.actual(arm)[:2]
        rows.extend(row(arm, *v) for v in stages(qs, records, h))
    return [
        "Earlier diagnostic panel. We chose the split after examining these results. Weak means absolute decision signal below 1/16. Follows requires a complete response matching the sign, whether correct or wrong. Of the correct signals, First lost counts wrong first tokens and Later lost counts failures after a correct first token. Recovered counts correct replies from wrong signals.",
        "",
        *table(
            "File/Task/Strength/N/Follows/Correct signal/First lost/Later lost/Recovered/Correct reply",
            rows,
            3,
        ),
    ]


def compare(qs, h, answers, ref):
    signs = previous.gate.signs(qs, h)
    if len(h) != len(qs) or any(len(v) != len(qs) for v in answers.values()):
        raise ValueError("Incomplete delivery comparison")
    rows, kept = [], []
    hits = {k: previous.correct(qs, text) for k, text in answers.items()}
    teacher = previous.correct(qs, ref)
    for kind in sorted({q.kind for q in qs}):
        ids = {i for i, q in enumerate(qs) if q.kind == kind}
        weak = {i for i in ids if abs(h[i]) < trial.LIMIT}
        target = teacher & ids
        prior = hits[cut.FULL] & ids
        for arm, text in answers.items():
            ok = hits[arm] & ids
            follow = {i for i in ids if signs[i] and signs[i] == text[i]}
            valid = {
                i for i in ids if text[i] in trial.guard.logic.panel.s.CODES[qs[i].code]
            }
            rows.append(
                row(
                    kind,
                    arm,
                    len(ids),
                    len(weak),
                    len(follow & weak),
                    len(follow - weak),
                    len(valid),
                    len(ok),
                    *previous.relative(qs, prior, ok),
                )
            )
            now = ok & target
            kept.append(
                row(
                    kind,
                    arm,
                    len(target),
                    len(now),
                    len(target - now),
                    len(now - prior),
                    len((prior & target) - now),
                )
            )
    return [
        "Pilot on a fixed subset of the earlier diagnostic prompts. Each file sees one question per request and has 24 tokens. Follow weak and Follow strong compare the generated answer with the original internal sign. Valid requires a completed answer in the requested format. Changes compare with Thought. Low and High resample eight whole scenarios. Better and Worse count scenarios.",
        "",
        *table(
            "Task/File/N/Weak/Follow weak/Follow strong/Valid/Right/Plus/Minus/Net/Low/High/Better/Worse",
            rows,
            2,
        ),
        "Responses retained within the direct 120B teacher’s successes. Gains and losses compare with Thought.",
        "",
        *table("Task/File/Teacher/Kept/Missed/Gained/Lost", kept, 2),
    ]


def completions(qs, rows):
    data = []
    for arm, (records, *_) in rows.items():
        starts = {
            i
            for i, (q, (ids, _)) in enumerate(zip(qs, records, strict=True))
            if ids[0] == LABELS[q.answer]
        }
        right = previous.correct(qs, previous.gate.answers(records))
        data.append(
            row(
                arm,
                len(records),
                len(starts),
                len(starts - right),
                len(right - starts),
                len(right),
                sum(ids[-1] == 2 for ids, _ in records),
                sum(len(ids) for ids, _ in records),
            )
        )
    return [
        "Start requires the requested answer token immediately. Lost counts correct starts that fail to finish correctly. Recovered includes responses with leading whitespace. Stopped counts end tokens within budget. Tokens exclude repeats.",
        "",
        *table("File/N/Start/Lost/Recovered/Right/Stopped/Tokens", data, 1),
    ]


def panels():
    lines, runtime = [], []
    for panel in trial.PANELS:
        if not trial.marker(panel, cut.RESET).is_file():
            continue
        s = trial.stage(panel)
        s.checked(panel, cut.RESET)
        rows = {arm: s.checked(panel, arm) for arm in trial.ARMS[panel][:-1]}
        ids, qs, _ = trial.sample(panel)
        costs = isolated(budget.costs)
        costs.trial, costs.gain = s, s.gain
        for arm, (rec, _, sec, rss) in rows.items():
            if arm not in trial.PATCH:
                runtime.append(costs.cost(panel, arm, sec, rss, len(rec)))
        lines.extend(
            [
                f"On {panel}, all {len(qs):,} original signals were reproduced across conditions. Reloading Thought reproduced every response.",
                "",
            ]
        )
        if panel == trial.PILOT:
            lines.extend(completions(qs, rows))
            answers = {
                arm: previous.gate.answers(result[0]) for arm, result in rows.items()
            }
            ref = budget.replies(first.data.trial.fresh.reference().checked()["rows"])
            lines.extend(compare(qs, rows[cut.FULL][1], answers, [ref[i] for i in ids]))
        elif panel == trial.STOCK:
            outputs = {
                budget.stock_report.pairs.TEACHER: (
                    budget.replies(budget.stock.reference().checked()["rows"]),
                    None,
                )
            }
            outputs.update(
                {
                    arm: (previous.gate.answers(result[0]), result[1])
                    for arm, result in rows.items()
                }
            )
            lines.extend(budget.stock_report.assess(qs, outputs))
            truth = previous.correct(qs, outputs[budget.stock_report.pairs.TEACHER][0])
            before = previous.correct(qs, outputs[cut.FULL][0]) & truth
            scored = []
            for name in rows:
                ok = previous.correct(qs, outputs[name][0]) & truth
                for k in budget.stock.KINDS:
                    ids = {i for i, q in enumerate(qs) if q.kind == k}
                    scored.append(
                        budget.costs.relative(
                            name, k, ok & ids, before & ids, truth & ids
                        )
                    )
            lines.extend(table("File/Task/Teacher/Kept/Missed/Gained/Lost", scored, 2))
        else:
            r = isolated(trial.guard)
            r.fit = SimpleNamespace(QUIET=cut.FULL)
            outputs = {
                name: r.direct.score.bridge.decode(qs, v[0]) for name, v in rows.items()
            }
            lines.extend(
                [
                    "Earlier reasoning problems. Changes are relative to Thought within each set of teacher successes.",
                    "",
                    *r.compare(qs, r.direct.teacher_rows(qs), outputs),
                ]
            )
    if runtime:
        lines.extend(budget.costs.cost_table(runtime))
    return lines


def tools():
    if not evidence.marker(cut.RESET).is_file():
        return []
    stage = evidence.stage(False)
    stage.checked(cut.RESET)
    before = stage.checked(cut.FULL)
    old = trial.budget.stage(trial.budget.TOOLS).sessions().checked(cut.FULL)
    if old[:2] != before[:2] or old[4] != before[4]:
        raise ValueError("Independent reference histories changed")
    reference = trial.control.logic.native.study.previous.route.tools.control.depth.s.source.previous.mm.entry.dense_report.teacher()[
        1
    ]
    rows = []
    for arm in evidence.ORDER[:-1]:
        hits = evidence.stage(arm in cut.SHORT).checked(arm)[0]
        for task in ("search", "reading"):
            rows.append(
                budget.costs.relative(
                    arm, task, hits[task], before[0][task], reference[task]
                )
            )
    return [
        "Independent search and reading on 240 sessions. Gains and losses compare with Thought on teacher successes. The restored file reproduced all previous responses and histories.",
        "",
        *table("File/Task/Teacher/Kept/Missed/Gained/Lost", rows, 2),
    ]


def report():
    if not cut.READY.is_file():
        return []
    ref = cut.checked()["short"]
    before = cut.deployment(cut.FULL)[1]
    head = cut.head(cut.FULL).stat().st_size
    cut.depth.tr.r.t.a.verify(ref, (cut.MODEL, cut.ADAPTER))
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "The shorter GGUF removes blocks 14 through 17. Block 13 computes the comparison. The former final block 18 now runs at 14. Parameters count model and adapter. File bytes include the separate output and command weights.",
        "",
        *table(
            "Blocks/Parameters/Bytes",
            [
                row(k, d["parameters"], d["bytes"] + head)
                for k, d in ((19, before), (15, ref))
            ],
            0,
        ),
        *observed(),
        "Fourfold and Quarter scale the stored output weights by four or one quarter at every step. Short and Short-fourfold use the smaller deployment. Strengthen and Opposite are interventions on the first decision only. They replace weak nonzero signals with magnitude 1/16 in the original or opposite direction. Neither uses the answer key.",
        "",
        *panels(),
        *tools(),
    ]
