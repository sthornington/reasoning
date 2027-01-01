"""Report physical savings separately from paired capabilities and execution."""

from statistics import mean

import dense_three_gqa_trial as trial
import dense_three_span_report as span
from dense_channel_report import table
from followups import row

g, br, x, t = trial.g, trial.bridge, trial.x, trial.t
TITLE = "**Can the student keep reasoning with half its attention groups?**"


def milestones():
    yield g.READY
    yield trial.marker(g.RESET)


def change(hit, base):
    return [len(hit), len(hit - base), len(base - hit)]


def replies():
    if not trial.marker(g.RESET).exists():
        return []
    trial.checked(g.RESET)
    qs = span.reference.exam()
    target = span.success(
        [(s, done) for _, s, _, done in span.reference.checked()["rows"]], qs
    )
    questions = t.b.confirm.questions()
    goal = br.scoring.score(
        questions,
        t.b.confirm.study().teacher().checked(t.b.t.s.TEST)["rows"],
        t.b.t.KINDS,
    )[1]
    runs, reasoning, commands, totals = [], [], [], []
    for arm in g.ORDER[:-1]:
        items, sec, rss = trial.checked(arm)
        n = x.N + len(t.b.d.source.repeats(x.N))
        cache, gpu, total = trial.buffers(arm)
        runs.append(
            row(
                arm,
                cache,
                f"{gpu:.2f}",
                f"{total:.2f}",
                f"{rss:.1f}",
                f"{1000 * sec / n:.2f}",
            )
        )
        short = items[len(qs) :]
        valid, _, all_hits = br.score(questions, br.decode(questions, short), None)
        turns = span.success([(s, tok[-1] == 2) for tok, s in items[: len(qs)]], qs)
        hits = {k: all_hits[k] & goal[k] for k in br.scoring.UNITS[:3]}
        matched = turns & target
        if arm == g.BASE:
            base, initial, prior, old = hits, matched, all_hits, turns
        totals.append(
            row(arm, *change(all_hits["answer"], prior["answer"]), *change(turns, old))
        )
        reasoning.append(
            row(arm, valid, *(v for k in hits for v in change(hits[k], base[k])))
        )
        commands.append(
            row(
                arm,
                *change(matched, initial),
                len(target - matched),
                len(turns - target),
            )
        )
    return [
        "Restoring Joint reproduced all 1,344 reference replies. Gains and losses use exact prompt identities relative to Joint. All correct replies, including those missed by the teacher, are counted first.",
        "",
        *table("File/Short of 384/Gained/Lost/History of 960/Gained/Lost", totals, 1),
        "Short reasoning within teacher successes. Valid counts allowed replies with a stop, including incorrect ones.",
        "",
        *table(
            "File/Valid/Answer/Gained/Lost/Reversal/Gained/Lost/Four/Gained/Lost",
            reasoning,
            1,
        ),
        "Single replies on supplied histories, with 24 tokens for each model. Missed counts teacher successes absent from the student.",
        "",
        *table("File/Retained/Gained/Lost/Missed/Student only", commands, 1),
        "Memory in MiB for a 512-token context. Device includes KV. All buffers includes device and host. Peak process RSS overlaps some of those allocations. Mean request time includes repeats.",
        "",
        *table("File/KV/Device/All buffers/RSS/ms per request", runs, 1),
    ]


def report():
    if not g.READY.exists():
        return []
    doc = g.checked(verify=True)
    rows = []
    for arm in g.CUTS:
        rows.append(
            row(
                arm,
                *(
                    f"{mean(r[arm][i] for r in doc['rows']):.4f}"
                    for i in range(len(g.COSTS))
                ),
            )
        )
    model = g.before()[1]
    sizes = []
    head = trial.e.path(trial.e.BOTH).stat().st_size
    if head != 934940:
        raise ValueError("Unexpected command head")
    for arm in g.ORDER[:-1]:
        ref = model if arm == g.BASE else doc["files"][arm]
        sizes.append(
            row(arm, f"{ref['parameters'] + 233728:,}", f"{ref['bytes'] + head:,}")
        )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-the-student-keep-reasoning-with-half-its-attention-groups). Selected protects the six development contrasts. Opposite keeps the four other groups in every block. All files include the unchanged adapter and command weights. Counts exclude runner code.",
        "",
        '<a id="can-the-student-keep-reasoning-with-half-its-attention-groups"></a>',
        "",
        *table("File/Parameters/Bytes", sizes, 1),
        "Mean relative squared error across 19 blocks on 1,872 development contexts. Each block is measured in isolation on the intact student. These estimates do not measure answer quality.",
        "",
        *table("File/Common/Premise/Instruction/Interaction/Stop/Evidence", rows, 1),
        *replies(),
    ]
