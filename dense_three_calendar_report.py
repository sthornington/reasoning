"""Report month conditioning at the pointer, after deployment and under swaps."""

import dense_three_calendar_sessions as transfer
import dense_three_calendar_swap as swap
import dense_three_observation_report as old
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Can the selected month retrieve its own measurement?**"
ANCHOR = "can-the-selected-month-retrieve-its-own-measurement"
fit, z = swap.fit, swap.z
cap = fit.cap
sessions = isolated(old.base.prior.previous)
sessions.z, sessions.fit = transfer, fit


def milestones():
    yield from (fit.READY, z.READY, swap.READY)
    for p in (cap.dev.p, cap.panel.p):
        yield from (p.REF, p.DEST)
    for p in transfer.PANELS:
        for a in transfer.ORDER:
            yield transfer.marker(p, a)


def pointers():
    rows = cap.checked()
    d = fit.checked()
    counts = []
    for a in fit.ORDER[:-1]:
        for label, start, end in zip(
            fit.SPLITS,
            (0, cap.TRAIN, cap.TRAIN + cap.dev.TEST),
            (cap.TRAIN, cap.TRAIN + cap.dev.TEST, cap.N),
            strict=True,
        ):
            now = d["positions"][a][start:end]
            good, first, query, other = set(), set(), 0, 0
            for i, ((h, t, _), j) in enumerate(zip(rows[start:end], now, strict=True)):
                if h[1] == t[0]:
                    query += 1
                if not 0 <= j < h[0]:
                    raise ValueError("Out of range candidate")
                if t[2] < t[3]:
                    first.add(i)
                if j == t[2]:
                    good.add(i)
                elif j == t[3]:
                    other += 1
            counts.append(
                row(
                    a,
                    label,
                    len(now),
                    query,
                    len(good),
                    len(good & first),
                    len(good - first),
                    other,
                    old.paired(good, 1),
                    old.paired(good, 4),
                )
            )
    return table(
        "Reader/Split/Count/Month located/Value located/First/Last/Other record/Both months/Both orders",
        counts,
        2,
    )


def reference(p, qs):
    out = {}
    if p.REF.exists():
        out["direct"] = old.order_score(qs, [(s, e) for _, s, _, e in p.checked(False)])
    if p.DEST.exists():
        out["deliberating"] = old.order_score(
            qs, [(s, e) for _, s, _, e, _ in p.deliberating()]
        )
    return out


def score(qs, data):
    return old.order_score(qs, [(s, ids[-1] == 2) for ids, s in data])


def compare(blocks):
    totals, conditions, retention, costs, change = [], [], [], [], []
    for i, p in enumerate((cap.dev.p, cap.panel.p)):
        label = fit.SPLITS[i + 1]
        qs = p.panel()
        refs = reference(p, qs)
        scores = dict(refs)
        for a, (data, _, _) in blocks.items():
            if a != fit.RESET:
                scores[a] = score(qs, data[i * p.TEST : (i + 1) * p.TEST])
        for a, (hits, values) in scores.items():
            totals.append(row(label, a, *values))
            if i:
                conditions.append(
                    row(
                        a,
                        *(sum(qs[j]["echo"] == e for j in hits) for e in (0, 1)),
                        *(sum(qs[j]["unit"] == u for j in hits) for u in (0, 1)),
                    )
                )
            if a in refs:
                continue
            original = scores[fit.BASE][0]
            change.append(
                row(
                    label,
                    a,
                    len(original - hits),
                    len(hits - original),
                    *old.base.subjects(qs, original, hits),
                )
            )
            for k, (gold, _) in refs.items():
                retention.append(
                    row(label, a, k, *old.base.prior.retained(gold, hits, original))
                )
    if blocks:
        counted = z.verify(
            cap.dev.held()[fit.BASE][0], blocks, fit.checked()["first"], cap.dev.TEST
        )
        for a in fit.ORDER[:-1]:
            _, sec, rss = blocks[a]
            costs.append(row(a, counted[a], f"{sec:.2f}", f"{rss:.1f}"))
    return [
        "Each evaluation panel has 384 supplied histories on 12 subjects. Value requires the correct third field. Complete also requires the decision, card and stop. First and Last split the histories equally. The 192 month pairs change only the requested month and any associated lookup. Value pair tests both values. Month, Instruction and Order require two complete replies. Eight requires all combinations for 48 groups.",
        "",
        *table(
            "Panel/Reader/Verdict/Value/Complete/First/Last/Value pair/Month/Instruction/Order/Eight",
            totals,
            2,
        ),
        "Single-digit histories have 192 cases per condition. Echo repeats the requested month in a lookup. No echo supplies only the card and measurements after the catalog command. Unit inserts magnitude before the cutoff.",
        "",
        *table("Reader/No echo/Echo/No unit/Unit", conditions, 1),
        "Lost and Gained count complete answers relative to Refit on each panel. The 95% intervals use 2,000 resamples of the 12 subject families. The panels reuse these families. Each teacher comparison uses the same supplied evidence. The direct budget is 24 tokens. The deliberating teacher has 768 tokens, including its answer.",
        "",
        *table("Panel/Reader/Lost/Gained/Change/Low/High", change, 2),
        *table(
            "Panel/Reader/Teacher/Right/Teacher right/Kept/Missed/Shared lost/Teacher gains/Lost/Gained",
            retention,
            3,
        ),
        *(
            [
                "Prediction checks count generated YES or NO openings for which the recorded comparison was active. All counted openings matched the predicted sign. Each run covers both panels and repeat cases. Refit matched its earlier replies and restoration reproduced all baseline replies.",
                "",
                *table("Reader/Prediction checks/Seconds/RSS MiB", costs, 1),
            ]
            if costs
            else []
        ),
    ]


def exchange():
    if not swap.READY.is_file():
        return []
    histories = cap.panel.panel()
    original = z.held()[fit.LINK][0][-cap.panel.TEST :]
    rows = []
    for a, (patched, _, _) in swap.held().items():
        exact, values = score(histories, patched)
        other = sum(
            ids[-1] == 2 and reply.strip() == histories[i ^ 1]["gold"]
            for i, (ids, reply) in enumerate(patched)
        )
        rows.append(
            row(
                a,
                len(exact),
                other,
                values[0],
                values[1],
                sum(x == y for x, y in zip(original, patched, strict=True)),
            )
        )
    return [
        "Diagnostic swaps on the 384 single-digit histories. Each intervention replays every unpatched input and then borrows a query vector from its paired request. Opposite counts complete replies correct for the other month. Identical counts exact token matches to Link. No intervention is used at deployment.",
        "",
        *table("Swap/Complete/Opposite/Verdict/Value/Identical", rows, 1),
    ]


def audit(histories, original, patched):
    """Reproduce the token-level and decimal checks in the reading room."""
    if not histories or len(histories) % 2:
        raise ValueError("Expected paired histories")
    omitted = 0
    for q, (ids, reply) in zip(histories, original, strict=True):
        whole, dot, fraction = q["gold"].rpartition(".")
        if (
            dot
            and fraction.isdigit()
            and int(fraction) != 0
            and ids[-1] == 2
            and reply.strip() == whole
        ):
            omitted += 1
    donor = [original[i ^ 1] for i in range(len(original))]
    return {
        "nonzero decimals omitted": omitted,
        "exact donor replies": {
            a: sum(x == y for x, y in zip(donor, rows, strict=True))
            for a, (rows, _, _) in patched.items()
        },
    }


def report():
    if not fit.READY.exists():
        return []
    pending = []
    for p in transfer.PANELS:
        if fit.RESET not in sessions.available(p):
            pending.append(p)
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "The 490,908,724-byte deployment has 1,046,616,320 body and adapter parameters. Link changes a routing flag and four unused coefficients of Refit. Two coefficients act on block 0 and two on block 12. Shift moves the query forward one position. Early and Late keep one block’s contribution each. Reverse negates all four coefficients. No other stored parameters change.",
        "",
        "The captured activations reproduce the original measurement choices. The first table scores positions before generating replies. Training uses separate names. Crossed reuses the earlier two-record diagnostic. Single digit uses new dates and questions, with one digit distinguishing the months. Other record counts selections of the competing value.",
        "",
        *pointers(),
        *compare(z.held() if z.READY.exists() else {}),
        *exchange(),
        (
            "Additional rollback checks pending for " + ", ".join(pending) + "."
            if pending
            else "Independent session and reasoning rollbacks verified."
        ),
        "",
        *sessions.searches(),
        *sessions.reasoning(),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        print(
            audit(
                cap.panel.panel(),
                z.held()[fit.LINK][0][-cap.panel.TEST :],
                swap.held(),
            )
        )
