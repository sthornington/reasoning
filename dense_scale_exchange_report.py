"""Paired effects of each physical channel exchange in two fixed backgrounds."""

import dense_scale_entry_report as entry
import dense_scale_exchange_trial as trial
from dense_channel_report import table
from followups import row

d, t, c = trial.d, trial.t, trial.c
PRIMARY = trial.TAG, trial.OTHER
START = "**Which single group exchanges help in both backgrounds?**"
UNITS = "answer", "reversal"


def pairs():
    yield "padded", d.LEFT
    yield "padded", d.RIGHT
    yield "fit", d.LEFT
    yield "fit", d.RIGHT
    yield d.LEFT, d.RIGHT
    for k in d.SITES:
        yield d.LEFT, f"add{k}"
        yield f"omit{k}", d.RIGHT


def consistent(changes):
    if len(changes) != 4:
        raise ValueError("Both contexts and draws required")
    return all(a > 0 and r >= 0 and v >= 0 and w <= 0 for a, r, v, w in changes)


def references(name):
    if name == trial.OTHER:
        other = trial.second.other
        qs, teacher = other.distinct(), other.study().teacher()
    elif name in (trial.TAG, trial.FIRST, trial.SECOND):
        qs = entry.ledger.early.load_panel(name)[0]
        teacher = entry.ledger.teacher(name)
    else:
        raise ValueError("Unknown decision panel")
    if any(
        (p.uid, p.prompt, p.answer) != (q.uid, q.prompt, q.answer)
        for p, q in zip(qs, teacher.s.study()[t.s.TEST], strict=True)
    ):
        raise ValueError("Mismatched teacher questions")
    if name in PRIMARY:
        model = trial.stage(name)
        fit, padded = model.checked(c.BASE), model.checked(t.REF)
    else:
        fit = entry.ledger.early.load_panel(name)[1]["fit"]
        padded = entry.ledger.reference(name)
    return qs, teacher.checked(t.s.TEST)["rows"], {"padded": padded, "fit": fit}


def panel(name):
    z = trial.stage(name)
    for m in trial.ENDPOINTS:
        trial.compare(name, m)
    qs, teacher, docs = references(name)
    docs.update({m: z.checked(m, t.DIRECT) for m in trial.layout.ARMS})
    return contrasts(name, qs, teacher, docs)


def contrasts(name, qs, teacher, docs):
    if len({v["tokens"] for v in docs.values()}) != 1:
        raise ValueError("Mismatched tokens")
    kinds = sorted({q.kind for q in qs})
    gold = entry.r.score(qs, teacher, kinds)
    groups = [sorted({q.group for q in qs if q.kind == kind}) for kind in kinds]
    if name in PRIMARY and (
        set(kinds) != set(t.KINDS) or list(map(len, groups)) != [8] * 4
    ):
        raise ValueError("Unexpected transfer groups")
    records = {m: entry.r.score(qs, doc["rows"], kinds) for m, doc in docs.items()}
    stats, moves, bands, costs, totals, gaps = [], [], [], [], [], []

    def kept(m, unit):
        return len(records[m][1][unit] & gold[1][unit])

    def delta(a, b):
        return (
            *(kept(b, u) - kept(a, u) for u in UNITS),
            *(records[b][0][i] - records[a][0][i] for i in (1, 4)),
        )

    for m, doc in docs.items():
        stats.append(row(m, *records[m][0], *(kept(m, u) for u in UNITS)))
        costs.append(
            row(
                m,
                sum(x[2] for x in doc["rows"]),
                sum(not x[3] for x in doc["rows"]),
                f"{sum(doc['buffers'].values()):.2f}",
                f"{doc['seconds']:.2f}",
            )
        )
    for a, b in pairs():
        for u, counts in entry.r.movements(records, a, b, gold):
            if u not in UNITS:
                continue
            moves.append(row(a, b, u, *counts))
            if name in PRIMARY:
                values = entry.groups.change(
                    groups, records[a][1][u], records[b][1][u], gold[1][u]
                )
                bands.append(row(a, b, u, *entry.groups.describe(values)))
    changes = {}
    for k in d.SITES:
        first, last = delta(d.LEFT, f"add{k}"), delta(f"omit{k}", d.RIGHT)
        changes[k] = first, last
        gaps.append(
            row(k, *first, *last, *(b - a for a, b in zip(first, last, strict=True)))
        )
    for i, unit in enumerate((*UNITS, "valid", "both wrong")):
        total = delta(d.LEFT, d.RIGHT)[i]
        isolated = sum(v[0][i] for v in changes.values())
        totals.append(row(unit, total, isolated, total - isolated))
    lines = [
        f"**{name.title()} decisions.** Right and Wrong count premise pairs with both decisions right or both wrong. Both requires both instructions. Complete requires all twelve replies. Kept and Pairs count teacher successes retained.",
        "",
        *table(
            "File/Asked/Valid/Correct/Right/Wrong/Both/Complete/Kept/Pairs", stats, 1
        ),
        "The first four changes add a single exchange to the residual selection. The next four add it to the other five. The last four subtract the first effect from the second. A positive Wrong change means more pairs with two errors.",
        "",
        *table(
            "Layer/Kept/Pairs/Valid/Wrong/Kept/Pairs/Valid/Wrong/Kept/Pairs/Valid/Wrong",
            gaps,
            0,
        ),
        "Observed compares the two endpoints. Sum adds six isolated effects. A gap measures departure from additivity on these outcomes.",
        "",
        *table("Unit/Observed/Sum/Gap", totals, 1),
        "Changes on the teacher’s successes.",
        "",
        *table(
            "From/To/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither", moves, 3
        ),
    ]
    if bands:
        lines += [
            "Descriptive central 95% ranges for the net change, resampling whole problems within each family.",
            "",
            *table("From/To/Unit/Groups/Up/Tie/Down/Net/Low/High", bands, 3),
        ]
    lines += [
        "Decoding costs exclude loading. MiB counts reported buffers.",
        "",
        *table("File/Tokens/Unfinished/MiB/Seconds", costs, 1),
    ]
    return lines, changes


def autonomous():
    b = trial.experiment().panel(trial.TOOLS)
    if not entry.tools.available(b):
        return []
    for m in trial.ENDPOINTS:
        trial.compare(trial.TOOLS, m)
    refs = entry.tools.refs()
    docs = {m: refs[m] for m in ("padded", "fit")}
    docs.update(entry.tools.tools_for(b, trial.layout.ARMS))
    goal = entry.dense_report.teacher()[1]
    rows = []
    for a, b in pairs():
        raw = docs[b][1][1]["data"]
        for task in ("search", "reading"):
            counts = entry.retained(
                docs[a][1][0][task], docs[b][1][0][task], goal[task]
            )
            rows.append(
                row(
                    a,
                    b,
                    task,
                    len(goal[task]),
                    *counts,
                    f"{sum(raw['buffers'].values()):.2f}",
                    f"{sum(raw[k]['seconds'] for k in ('first', 'second')):.2f}",
                )
            )
    return [
        "Independent search on the same simulated sources and a separate reading control. Right request requires the correct source and key.",
        "",
        *entry.tools.action_rows(docs),
        "Teacher successes retained. Buffers and time cover both tasks for the second file.",
        "",
        *table(
            "From/To/Task/Teacher/Before/After/Shared/Gained/Lost/Neither/MiB/Seconds",
            rows,
            3,
        ),
    ]


def report():
    if not d.READY.is_file():
        return []
    refs = d.checked(verify=True)["refs"]
    sizes = {(v["parameters"], v["bytes"]) for v in refs.values()}
    if len(sizes) != 1:
        raise ValueError("Unequal deployment cost")
    n, size = sizes.pop()
    masks = d.parent.study.checked()
    effects = []
    for k, (old, new) in d.changes(masks).items():
        scores = masks[k]["scores"]
        effects.append(
            row(
                k,
                "yes" if k in d.ADAPTED else "no",
                *(
                    f"{scores[u][new] - scores[u][old]:.8f}"
                    for u in ("residual", "memory", "scrambled")
                ),
            )
        )
    lines = [
        START
        + f" [Protocol](ACTIVATIONS.md#which-of-six-channel-exchanges-change-a-decision-at-228b). Twelve reversible edits each leave {n:,} parameters and {size:,} bytes including the adapter. The two endpoints agree on 431 of 437 retained groups. Add substitutes one group of 256 channels from scrambled14 into residual14. Omit performs the inverse on scrambled14. The transfer draws helped motivate this experiment. The comparisons are exploratory.",
        "",
        "Difference in the training score for removing one group at a time, incoming minus outgoing. Memory uses the actual key and value projections. Adapter indicates whether the corresponding adapter input also changed.",
        "",
        *table("Layer/Adapter/Residual/Memory/Scrambled", effects, 2),
    ]
    seen = {}
    for name in (*PRIMARY, trial.FIRST, trial.SECOND):
        if trial.stage(name).marker(c.RESET).is_file():
            data, seen[name] = panel(name)
            lines.extend(data)
    if all(name in seen for name in PRIMARY):
        passed = [
            str(k)
            for k in d.SITES
            if consistent([effect for name in PRIMARY for effect in seen[name][k]])
        ]
        lines.extend(
            [
                "Layers passing all four comparisons under the prespecified rule include "
                + ", ".join(passed)
                + "."
                if passed
                else "No layer passed all four comparisons under the prespecified rule.",
                "",
            ]
        )
    return [*lines, *autonomous()]
