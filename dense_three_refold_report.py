"""Held projection errors and independently generated commands after refitting."""

from statistics import mean

import dense_three_depth_report as depth
import dense_three_gqa_report as before
import dense_three_refold_trial as trial
from dense_channel_report import table
from followups import row

f, g, x, t = trial.fit, trial.fit.g, trial.x, trial.t
span, br = before.span, before.br
TITLE = "**Can surviving heads reconstruct the missing attention output?**"


def milestones():
    yield f.READY
    yield trial.marker(f.RESET)


def performance():
    if not trial.marker(f.RESET).exists():
        return []
    trial.checked(f.RESET)
    histories = span.reference.exam()
    target = span.success(
        [(s, d) for _, s, _, d in span.reference.checked()["rows"]], histories
    )
    qs = t.b.confirm.questions()
    goal = br.scoring.score(
        qs, t.b.confirm.study().teacher().checked(t.b.t.s.TEST)["rows"], t.b.t.KINDS
    )[1]
    totals, reasons, commands, costs = [], [], [], []
    verbs = {t.c.s.WORDS[k][0]: k for k in t.e.TAGS}
    for arm in (g.BASE, *f.ORDER[:-1]):
        engine = trial.prior if arm == g.BASE else trial
        items, sec, rss = engine.checked(arm)
        n = x.N + len(t.b.d.source.repeats(x.N))
        cache, gpu, total = engine.buffers(arm)
        costs.append(
            row(
                arm,
                cache,
                f"{gpu:.2f}",
                f"{total:.2f}",
                f"{rss:.1f}",
                f"{1000 * sec / n:.2f}",
            )
        )
        h, short = items[: len(histories)], items[len(histories) :]
        count = sum(
            verbs.get(tok[0]) == q["gold"].split()[0]
            for (tok, _), q in zip(h, histories, strict=True)
        )
        opened = depth.openings(qs, short)[1]
        valid, _, all_hits = br.score(qs, br.decode(qs, short), None)
        turns = span.success([(s, tok[-1] == 2) for tok, s in h], histories)
        hits = {k: all_hits[k] & goal[k] for k in br.scoring.UNITS[:3]}
        matched = turns & target
        if arm == g.BASE:
            base, initial = hits, matched
        totals.append(
            row(
                arm,
                opened,
                valid,
                len(all_hits["answer"]),
                count,
                len(turns),
                sum(tok[-1] == 2 for tok, _ in items),
            )
        )
        reasons.append(
            row(arm, *(v for k in hits for v in before.change(hits[k], base[k])))
        )
        commands.append(
            row(
                arm,
                *before.change(matched, initial),
                len(target - matched),
                len(turns - target),
            )
        )
    return [
        "Restoring the compact file reproduced its 1,344 original replies. Joint is the intact 1.82B student. Selected is the uncorrected 1.54B cut. Opening and Action score only the first token. Short and History require complete answers on 384 and 960 prompts. Stopped counts terminations in both panels.",
        "",
        *table("File/Opening/Valid/Short/Action/History/Stopped", totals, 1),
        "Retained reasoning successes. Gains and losses are among the teacher's successes, relative to Joint on the same prompts.",
        "",
        *table(
            "File/Answer/Gained/Lost/Reversal/Gained/Lost/Four/Gained/Lost", reasons, 1
        ),
        "Retained complete replies among the teacher's 664 correct one-step responses, with gains and losses relative to Joint.",
        "",
        *table("File/Retained/Gained/Lost/Missed/Student only", commands, 1),
        "Runtime costs in MiB and milliseconds. Device includes KV. Process RSS may overlap the buffers. Mean request time includes repeats.",
        "",
        *table("File/KV/Device/All buffers/RSS/ms per request", costs, 1),
    ]


def report():
    if not f.READY.exists():
        return []
    errors = f.checked(verify=True)["errors"]
    rows = [
        row(
            arm,
            *(f"{mean(r[arm][j] for r in errors):.4f}" for j in range(len(f.METRICS))),
        )
        for arm in f.ORDER[:-1]
    ]
    wins = [
        sum(r[f.ALL][i] < r[f.END][i] for r in errors) for i in range(len(f.METRICS))
    ]
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-surviving-heads-reconstruct-the-missing-attention-output). Selected keeps the original projections after the attention cut. End fits the missing output on the last token. Throughout includes six earlier tokens per prompt. Each 1.54B deployment uses 712,737,884 bytes before runner code. Only the output matrices differ.",
        "",
        '<a id="can-surviving-heads-reconstruct-the-missing-attention-output"></a>',
        "",
        "Average relative squared error of the quantized projection in 19 individual blocks. We reserved 384 short questions and 60 tool contexts from fitting. Selection had already used the development contexts. Prefix measures six sampled earlier positions per input.",
        "",
        *table("File/Short end/Short prefix/Tool end/Tool prefix", rows, 1),
        f"Throughout had lower error than End in {wins[1]} of 19 blocks on the earlier question positions and {wins[3]} of 19 on the earlier tool positions. At the final position these counts were {wins[0]} and {wins[2]}. These diagnostics use intact inputs to each block.",
        "",
        *performance(),
    ]
