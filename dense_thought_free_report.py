"""Pair generated replies only after independent inference."""

from statistics import mean

import dense_thought_free as v
import dense_thought_report as r
import dense_thought_trial as t
from followups import row
from skills_probe import digest

h = v.h


def score(items, rows, reference, prior=None):
    answers = r.correct(items, [(ans, n, done, bool(ans)) for ans, n, done in rows])
    baseline = answers if prior is None else prior
    details = []
    for name in ("all", *h.t.c.DOMAINS):
        ix = [i for i, q in enumerate(items) if name in ("all", q.domain)]
        correct = answers.intersection(ix)
        before = baseline.intersection(ix)
        ref = reference.intersection(ix)
        details.append(
            (
                name,
                len(ix),
                len(correct),
                sum(not rows[i][2] for i in ix),
                sum(rows[i][2] and not rows[i][0] for i in ix),
                len(r.groups(correct, ix)),
                len(correct & ref),
                len(ref - correct),
                len(correct - before),
                len(before - correct),
            )
        )
    return answers, details


def report():
    if not v.marker(v.SMALL).exists():
        return []
    cfg = h.config()
    panels = h.c.cases()
    results = {}
    costs = []
    for k in v.ORDER:
        if not v.marker(k).exists():
            break
        doc = v.checked(k)
        results[k] = doc["rows"]
        extra = (
            v.fit.checked()["files"][k]["solo"]
            if k in v.EDITS
            else {"params": 0, "bytes": 0}
        )
        size = v.net.model(v.WIDE if k == v.WIDE else v.SMALL).stat().st_size
        params = 3244981248 if k == v.WIDE else v.net.n.SIZE
        costs.append(
            row(
                k,
                f"{params + extra['params']:,}",
                f"{size + extra['bytes']:,}",
                f"{sum(doc['buffers'].values()):,.2f}",
                f"{doc['seconds']:.2f}",
                f"{mean(x[1] for x in doc['rows']):.1f}",
            )
        )
    lines = [
        "### How close did the students get with the same token allowance?",
        "",
        "The [independent generation test](ACTIVATIONS.md#what-does-the-student-recover-with-the-same-time-to-think) uses the same instructions, a 768-token limit and native generation. Only a finished YES or NO counts. Invalid covers other finished responses. Groups require all four answers. Kept and missed refer to the teacher’s generated successes. Gains and losses compare to compact generation. These are development questions.",
        "",
    ]
    now = t.verified(t.BASE)["rows"]
    for j, k in enumerate(h.c.NEW):
        items = panels[k]
        teacher = h.checked(cfg, k)
        if teacher["prompts"] != digest([q.prompt for q in items]):
            raise ValueError("Unpaired teacher")
        ref = r.correct(items, teacher["rows"])
        ix = slice(j * v.fit.p.N, (j + 1) * v.fit.p.N)
        base = None
        pairs = []
        for key, rows in results.items():
            hits, details = score(items, rows[ix], ref, base)
            if key == v.SMALL:
                base = hits
            pairs.extend(row(key, *rec) for rec in details)
        immediate = r.r.stats(
            items, [z[0] - z[1] for _, _, z in now[ix]], range(len(items))
        )[1]
        lines.extend(
            [
                f"On the {k} wording, compact changed from {len(immediate)} immediate choices correct to {len(base)} correct after generation. It gained {len(base - immediate)} and lost {len(immediate - base)}. The teacher solved {len(ref)} of {len(items)} with generation.",
                "",
                f"| {k.capitalize()} | Family | N | Right | Unfinished | Invalid | Groups | Kept | Missed | Gained | Lost |",
                "|---|---|" + "---:|" * 9,
                *pairs,
                "",
            ]
        )
    lines.extend(
        [
            "Reported buffers include model, compute, cache and adapters. Seconds are for all 256 questions in batches, excluding startup.",
            "",
            "| File | Parameters | Bytes | Buffers MiB | Seconds | Mean output tokens |",
            "|---|" + "---:|" * 5,
            *costs,
            "",
        ]
    )
    if v.RESET in results:
        lines.extend(
            [
                "Reopening compact reproduced the answer categories, finish flags and generated token counts.",
                "",
            ]
        )
    return lines
