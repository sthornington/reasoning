"""Test whether replacing weights recovers complete independently written commands."""

import dense_three_card_tools as tools
import dense_three_route_fit_report as old
from dense_channel_report import table
from followups import row

trial, edit = tools.trial, tools.edit
p, route, br = trial.p, trial.route, old.br
TITLE = "**Can block 20 take the place of block 19 at the same size?**"


def milestones():
    yield trial.marker(edit.RESET)
    yield tools.stage().marker(edit.RESET)


def challenge(cases, items):
    if len(items) != 2 * len(cases) or len(cases) % 4:
        raise ValueError("Incomplete new-number panel")
    right = []
    for i, (_, _, text) in enumerate(cases):
        raw = list(items[2 * i][0])
        forced = list(items[2 * i + 1][0])
        right.append((raw == text, forced[:3] == text[2:5], forced == text[2:]))
    out = []
    for hits in zip(*right, strict=True):
        out.extend(
            (sum(hits), sum(all(hits[k : k + 4]) for k in range(0, len(hits), 4)))
        )
    return out


def unfinished(items):
    seq = [tokens for tokens, _ in items]
    limited = [x for x in seq if x[-1] != 2]
    repeated = [
        x
        for x in limited
        if any(
            x[-k:] == x[-2 * k : -k] == x[-3 * k : -2 * k]
            for k in range(1, len(x) // 3 + 1)
        )
    ]
    no = p.tr.probe.states.WORDS["NO"][0]
    return [
        sum(map(len, seq)),
        len(limited),
        len(repeated),
        sum(x[-1] == no for x in limited),
    ]


def generated():
    if not trial.marker(edit.RESET).is_file():
        return []
    meta = edit.checked(verify=True)
    trial.checked(edit.RESET)
    qs = trial.b.confirm.questions()
    truth = br.scoring.score(
        qs,
        trial.b.confirm.study().teacher().checked(trial.b.t.s.TEST)["rows"],
        trial.b.t.KINDS,
    )[1]
    original = route.reference.winners(p.tr.checked(edit.KEY))
    history = p.tr.probe.states.checked()
    positions = p.tr.commands.manifest()[0]
    copies, earlier, prior, limits = [], [], [], []
    for arm in edit.ORDER[:-1]:
        items, sec, rss = trial.checked(arm)
        cases = trial.cases()
        copies.append(row(arm, *challenge(cases, items[route.COUNT :])))
        regular = items[: route.COUNT]
        limits.append(
            row(
                arm,
                *unfinished(regular[: -route.SHORT] + items[route.COUNT :]),
                *unfinished(regular[-route.SHORT :])[:2],
            )
        )
        starts = original.copy()
        for k, (tokens, _) in zip(route.held(), regular[: -route.SHORT], strict=True):
            starts[k] = tokens[0]
        scores = route.reference.score(starts, positions, history)
        exact, ended = old.commands(regular)
        n = trial.COUNT + len(trial.b.d.source.repeats(trial.COUNT))
        earlier.append(
            row(
                arm,
                *scores[:3],
                scores[5],
                scores[7],
                exact,
                ended,
                f"{1000 * sec / n:.2f}",
                f"{rss:.1f}",
            )
        )
        valid, _, hit = br.score(qs, br.decode(qs, regular[-route.SHORT :]), truth)
        if arm == edit.BASE:
            base = hit
        prior.append(
            row(
                arm,
                valid,
                *(
                    x
                    for u in br.scoring.UNITS[:3]
                    for x in (len(hit[u]), len(hit[u] - base[u]), len(base[u] - hit[u]))
                ),
            )
        )
    ref = meta["files"][edit.STACK]
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-block-20-take-the-place-of-block-19-at-the-same-size). "
        f"Each deployment has {ref['parameters'] + 2816:,} parameters and {ref['bytes'] + 11280:,} bytes including the residual connection. Relative error on the converted value projection was {meta['relative']:.4f}. Every token matched on restoring Base.",
        "",
        "Base uses the word correction. Stack adds continuation and action corrections. Control substitutes block 15. The other three rows substitute attention alone, the feed-forward update alone or the whole of block 20. Each substitution starts from Stack.",
        "",
        "Each test covers 96 new histories with changed numbers. Exact requires the entire command independently. For Card and Suffix we supply the verdict and following space. Card requires three correct digits and Suffix requires every remaining token including termination. Four requires all changes to the requested and irrelevant numbers, out of 24 sets.",
        "",
        *table("Model/Exact/Four/Card/Four/Suffix/Four", copies, 1),
        "Earlier diagnostic. Search and Decide count correct openings out of 192 each. Four covers 48 sets of opening tokens. Argument counts correct tokens among 300 supplied prefixes. Early counts premature stops. Exact and Ended refer to 48 independent commands. Mean time and peak resident memory in MiB cover all 1,332 requests plus repeats.",
        "",
        *table(
            "Model/Search/Decide/Four/Argument/Early/Exact/Ended/ms per request/RSS",
            earlier,
            1,
        ),
        "Exploratory check of slow replies. There are 948 tool requests and 384 short answers. Limits count hitting the 24-token maximum without a stop. Repeat requires three identical consecutive spans at the end of a limited reply. Final NO counts limited tool replies that ended on the NO token. Tokens include stop tokens and exclude timing repeats.",
        "",
        *table(
            "Model/Tool tokens/Limits/Repeat/Final NO/Short tokens/Limits", limits, 1
        ),
        "Previous reasoning comparison on 384 prompts. Gains and losses are relative to Base within the teacher's successes.",
        "",
        *table(
            "Model/Valid/Answers/Gained/Lost/Reversals/Gained/Lost/Four/Gained/Lost",
            prior,
            1,
        ),
    ]


def report():
    return generated() + old.evidence_rows(
        "card replacement", tools.stage(), edit.ORDER
    )
