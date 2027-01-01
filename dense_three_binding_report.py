"""Compare selector state with actual emission, teacher successes and search."""

from collections import Counter

import dense_three_binding_external as external
import dense_three_compare_report as previous
from dense_channel_report import table
from followups import row

trial, e, d, t = external.trial, external.e, external.d, external.t
TITLE = "**Can we remove a preference for a record without losing the requested name?**"


def milestones():
    yield e.READY
    yield trial.stage().marker(e.PRIOR)
    yield trial.stage().marker(e.RESET)
    yield external.DEST
    yield external.sessions().marker(e.RESET)


def classify(seq, gold, tokens, trace, sites):
    if len(gold) != 10 or len(trace) != len(tokens) or not tokens or len(sites) != 3:
        raise ValueError("Wrong card trace")
    cards = [[seq[k] for k in cols] for cols in sites]
    if cards.count(gold[2:5]) != 1:
        raise ValueError("Ambiguous expected card")
    target = sites[cards.index(gold[2:5])][0]
    start = trace[0][0] == target
    first = next(
        (k for k, (a, b) in enumerate(zip(tokens, gold)) if a != b),
        min(len(gold), len(tokens)),
    )
    if list(tokens) == gold:
        reason = "exact"
    elif first < 2:
        reason = "opening"
    elif first >= 5:
        reason = "after"
    else:
        pick, slot, active, native = trace[first]
        if not active:
            reason = "gate"
        elif slot != 13 + first:
            reason = "field"
        elif pick >= len(seq):
            reason = "generated"
        elif pick != target:
            reason = "key"
        elif tokens[first] == native:
            reason = "logit"
        else:
            raise ValueError("Correct pointer and slot emitted the wrong token")
    return start, reason


def totals(records):
    c = Counter(tag for _, tag in records)
    tags = ("exact", "opening", "key", "generated", "field", "gate", "logit", "after")
    if set(c) - set(tags):
        raise ValueError("Unexpected failure")
    return [sum(p for p, _ in records), *(c[k] for k in tags)]


def groups(hits, width):
    if not hits <= set(range(d.EXAM)) or d.EXAM % width:
        raise ValueError("Unpaired transfer")
    return {
        i // width for i in range(0, d.EXAM, width) if set(range(i, i + width)) <= hits
    }


def scoring():
    if not trial.stage().marker(e.PRIOR).exists():
        return []
    final = trial.stage().marker(e.RESET).exists()
    if final:
        trial.checked(e.RESET)
    panels = d.checked()["rows"][d.TRAIN :]
    known = t.c.checked()[192:]
    decisions, accuracy, short = [], [], []
    solved = {}
    br = previous.br
    qs = t.b.confirm.questions()
    goal = br.scoring.score(
        qs, t.b.confirm.study().teacher().checked(t.b.t.s.TEST)["rows"], t.b.t.KINDS
    )[1]
    old = t.checked(t.e.BASE)[0][-384:]
    before = br.score(qs, br.decode(qs, old), goal)[2]
    for arm in e.ORDER[:-1] if final else [e.PRIOR]:
        items, traces, sec, rss = trial.checked(arm)
        valid, _, hit = br.score(qs, br.decode(qs, items[-384:]), goal)
        short.append(
            row(
                arm,
                sum(a != b for a, b in zip(items[-384:], old, strict=True)),
                valid,
                *(
                    v
                    for k in br.scoring.UNITS[:3]
                    for v in previous.previous.old.change(hit[k], before[k])
                ),
                f"{1000 * sec / (trial.N + len(t.b.d.source.repeats(trial.N))):.2f}",
                f"{rss:.1f}",
            )
        )
        solved[arm] = []
        for k, domain in enumerate(("Quakes", "Rain", "Earlier")):
            start = k * d.EXAM
            panel = panels[start : start + d.EXAM] if k < 2 else known
            sl = slice(start, start + len(panel))
            records = []
            for (seq, gold), (tok, _), trace in zip(
                panel, items[sl], traces[sl], strict=True
            ):
                sites = d.positions(seq) if k < 2 else t.f.p.card_positions(seq)[:3]
                records.append(classify(seq, gold, tok, trace, sites))
            decisions.append(row(arm, domain, *totals(records)))
            if k < 2:
                solved[arm].append(
                    {i for i, (_, reason) in enumerate(records) if reason == "exact"}
                )
    if final and external.DEST.exists():
        replies = external.teacher().checked()["rows"]
        keys = external.exam()
        solved["120B"] = []
        for k in (0, 1):
            sl = slice(k * d.EXAM, (k + 1) * d.EXAM)
            solved["120B"].append(
                {
                    i
                    for i, ((_, text, _, ended), q) in enumerate(
                        zip(replies[sl], keys[sl], strict=True)
                    )
                    if ended and text.strip() == q["gold"]
                }
            )
    paired = []
    for arm, tests in solved.items():
        for k, domain in enumerate(("Quakes", "Rain")):
            hits = tests[k]
            accuracy.append(
                row(
                    arm,
                    domain,
                    len(hits),
                    len(groups(hits, 3)),
                    len(groups(hits, 12)),
                    *(sum(i // 144 == j for i in hits) for j in range(3)),
                )
            )
            if "120B" in solved and arm != "120B":
                target = solved["120B"][k]
                saved = hits & target
                base = solved[e.PLAIN][k] & target
                triples = groups(target, 3)
                kept = groups(saved, 3)
                paired.append(
                    row(
                        arm,
                        domain,
                        len(target),
                        len(saved),
                        len(target - saved),
                        len(saved - base),
                        len(base - saved),
                        len(triples),
                        len(kept),
                        len(triples - kept),
                    )
                )
    return [
        (
            "Restoration reproduced all 1,440 original Joint replies and selector traces. "
            if final
            else "Only the earlier comparison is ready. Other edits await restoration. "
        )
        + "Prior reproduced the earlier 192 decisions and 384 reasoning replies. Each new domain has 432 prompts from 12 groups of names. Start counts correct card locations before decoding. Exact requires the whole correct reply. Subsequent columns partition errors by first divergence. Opening covers the first two tokens. During the card, Key chose another input position, Generated chose a position in the reply, Field selected the wrong coordinate or none, Gate suppressed the head, and Logit retained the ordinary token despite a correct copy proposal. After covers errors following a correct card.",
        "",
        *table(
            "Head/Domain/Start/Exact/Opening/Key/Generated/Field/Gate/Logit/After",
            decisions,
            2,
        ),
        "Triple requires changing just the requested subject across all three records. Twelve requires all three subjects under both instructions on both sides of the threshold. One, Two and Three divide correct replies by requested name length in the question. Each length has 144 prompts.",
        "",
        *table("Head/Domain/Full/Triple/Twelve/One/Two/Three", accuracy, 2),
        *(
            [
                "Successes of the 120B teacher retained under the same 24-token direct limit. Gained and Lost compare with the ordinary refit within teacher successes. The final three columns require all three requests.",
                "",
                *table(
                    "Head/Domain/Teacher/Kept/Missed/Gained/Lost/Triples/Kept/Missed",
                    paired,
                    2,
                ),
            ]
            if paired
            else []
        ),
        "Reasoning guard on the previous 384 replies. Changed compares to the smaller student with the command head disabled. Gains and losses compare against the same reference within teacher successes. Time per request and process RSS in MiB cover the 1,440 prompts, repeated requests and diagnostic recording.",
        "",
        *table(
            "Head/Changed/Valid/Answers/Gained/Lost/Reversals/Gained/Lost/Four/Gained/Lost/ms per request/RSS",
            short,
            1,
        ),
    ]


def report():
    if not e.READY.is_file():
        return []
    rows = []
    for arm, (ok, g, bias, signal, norm) in e.checked()["stats"].items():
        rows.append(row(arm, ok, g, f"{bias:.4f}", f"{signal:.4f}", f"{norm:.4f}"))
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-we-remove-a-preference-for-a-record-without-losing-the-requested-name). Development only. Joint uses the existing pointer. Plain retrains one column on 288 contexts. Remove subtracts the component that favors a record across requests. Add reverses that change and Permuted shuffles its channels. All three edits have the same length relative to Plain. Bias measures the root mean square of the centered score averaged across requests. Signal measures the mean requested score above the three-record average.",
        "",
        *table("Head/Locations/Triples/Bias/Signal/Edit norm", rows, 1),
        *scoring(),
        *previous.actions.evidence_rows(
            "the record selection edit", external.sessions(), external.ORDER
        ),
    ]
