"""Physical removals scored on fresh numbers, changed layouts, reasoning and tools."""

import dense_three_card_report as card
import dense_three_depth_report as depth
import dense_three_fifth_tools as actions
import dense_three_transfer_report as transfer
from dense_channel_report import table
from followups import row

t, e, br = actions.trial, actions.e, card.br
TITLE = "**What survives deleting one more block from the 2.01B file?**"


def milestones():
    yield e.READY
    yield t.marker(t.PANEL, "omit17")
    for panel in (t.PANEL, t.GENERAL):
        yield t.marker(panel, e.RESET)
    yield actions.stage().marker(e.RESET)


def change(hits, base):
    return len(hits), len(hits - base), len(base - hits)


def cross(cases, items):
    if len(items) != len(cases) * 4 or len(cases) % 4:
        raise ValueError("Missing position comparison")
    n = len(cases) * 2
    a, b = items[:n], items[n:]
    whole, card_only = set(), set()
    for i, (_, _, target) in enumerate(cases):
        if all(list(group[i * 2][0]) == target for group in (a, b)):
            whole.add(i)
        if all(list(group[i * 2 + 1][0][:3]) == target[2:5] for group in (a, b)):
            card_only.add(i)
    return [
        len(whole),
        len(card_only),
        sum(set(range(i, i + 4)) <= card_only for i in range(0, len(cases), 4)),
    ]


def positions(cases, block, first):
    if len(block) != len(cases) * 2:
        raise ValueError("Missing card copy")
    counts = [0] * 5
    for (_, prompt, target), (tokens, _) in zip(cases, block[1::2], strict=True):
        seq = t.reorder(prompt) if first else prompt
        cards = [tuple(seq[i] for i in group) for group in t.p.card_positions(seq)[:3]]
        if cards[0 if first else 2] != tuple(target[2:5]):
            raise ValueError("Wrong requested card")
        sources = [i for i, card in enumerate(cards) if tuple(tokens[:3]) == card]
        counts[sources[0] if len(sources) == 1 else 3 if sources else 4] += 1
    return counts


def commands():
    if not t.marker(t.PANEL, "omit17").exists():
        return []
    final = t.marker(t.PANEL, e.RESET).exists()
    if final:
        t.checked(t.PANEL, e.RESET)
    qs = t.b.confirm.questions()
    teacher = br.scoring.score(
        qs, t.b.confirm.study().teacher().checked(t.b.t.s.TEST)["rows"], t.b.t.KINDS
    )[1]
    sets, results, moves, resources = [], [], [], []
    sources, starts = [], []
    for arm in e.ORDER[:-1] if final else (e.BASE, "omit17"):
        items, sec, rss = t.checked(t.PANEL, arm)
        earlier = {
            i
            for i, (q, (answer, _)) in enumerate(
                zip(t.commands(), items[:48], strict=True)
            )
            if list(answer) == q["ids"]
        }
        valid, _, hits = br.score(qs, br.decode(qs, items[48:432]), teacher)
        starts.append(
            row(
                arm,
                *depth.openings(qs, items[48:432]),
                *card.unfinished(items[48:432])[:2],
            )
        )
        if arm == e.BASE:
            before, ref = hits, earlier
        for label, block in (("Last", items[432:624]), ("First", items[624:])):
            sets.append(row(arm, label, *card.challenge(t.card.cases(), block)))
            sources.append(
                row(arm, label, *positions(t.card.cases(), block, label == "First"))
            )
        results.append(
            row(arm, *change(earlier, ref), *cross(t.card.cases(), items[432:]))
        )
        moves.append(
            row(
                arm,
                valid,
                *(v for u in br.scoring.UNITS[:3] for v in change(hits[u], before[u])),
            )
        )
        n = len(items) + len(t.b.d.source.repeats(len(items)))
        resources.append(
            row(
                arm,
                *card.unfinished(items[:48] + items[432:]),
                f"{1000 * sec / n:.2f}",
                f"{rss:.1f}",
            )
        )
    return [
        (
            "Restoring the parent reproduced all 816 replies. "
            if final
            else "Interim comparison pending two control files and rollback. "
        )
        + "The first 432 predictions from Original matched the previous action file. Last and First refer to the position of the requested card. Each has 96 new-number histories. Exact requires a complete command. Card and Suffix supply the first two tokens and require three correct digits or the whole remainder. Four requires all four number changes, out of 24 sets.",
        "",
        *table("File/Position/Exact/Four/Card/Four/Suffix/Four", sets, 2),
        "Which card did the three generated digits match after the supplied verdict and space? Multiple means more than one card shared that number. None includes incomplete numbers.",
        "",
        *table("File/Requested/First/Middle/Last/Multiple/None", sources, 2),
        "Earlier counts whole commands among the 48 earlier histories. Gained and Lost compare those cases with Original. Across the 96 changes, Exact and Card require success with both card orders. Eight requires every digit string in both orders and all four number changes, out of 24 sets.",
        "",
        *table("File/Earlier/Gained/Lost/Exact both/Card both/Eight", results, 1),
        "Short questions previously solved by the teacher. Valid covers all 384. Answers, Reversals and Four have ceilings of 380, 188 and 92. Gained and Lost compare with Original.",
        "",
        *table(
            "File/Valid/Answers/Gained/Lost/Reversals/Gained/Lost/Four/Gained/Lost",
            moves,
            1,
        ),
        "The first two columns count permitted and correct first tokens on 384 questions. Invalid after counts replies that started with a permitted token and ended invalid. Lost right counts those that started correctly and ended invalid. Limits count running out of tokens.",
        "",
        *table(
            "File/Permitted/Correct first/Invalid after/Lost right/Tokens/Limits",
            starts,
            1,
        ),
        "Tool tokens include stops for 432 tool requests before timing repeats. Limits count running out of tokens. Repeat counts limited replies that end in three identical spans. Final NO counts limited replies ending in that token. Time and peak resident memory in MiB cover all 816 prompts plus repeats.",
        "",
        *table(
            "File/Tool tokens/Limits/Repeat/Final NO/ms per request/RSS", resources, 1
        ),
    ]


def general():
    if not t.marker(t.GENERAL, e.RESET).exists():
        return []
    t.checked(t.GENERAL, e.RESET)
    z = transfer.d.stage()
    qs = z.questions()
    teacher = z.study().teacher()
    key = None
    rows, summary, paired = [], [], []
    if teacher.marker(transfer.s.TEST).is_file():
        key = br.scoring.score(
            qs, teacher.checked(transfer.s.TEST)["rows"], transfer.d.FAMILIES
        )[1]["both"]
        paired.append(row("120B", *transfer.counts(key)[:4], 0, 0))
    for arm in e.ORDER[:-1]:
        items, sec, _ = t.checked(t.GENERAL, arm)
        raw, hit = br.scoring.score(qs, br.decode(qs, items), transfer.d.FAMILIES)
        groups = hit["both"]
        if arm == e.BASE:
            before = groups
        rows.append(
            row(
                arm,
                *raw[1:4],
                *transfer.counts(groups)[:4],
                len(groups - before),
                len(before - groups),
                f"{sec:.2f}",
            )
        )
        for family in transfer.d.FAMILIES:
            summary.append(row(arm, family, *transfer.counts(groups, family)[:4]))
        if key is not None:
            shared = groups & key
            paired.append(
                row(
                    arm,
                    *transfer.counts(shared)[:4],
                    len(shared - before),
                    len((key & before) - shared),
                )
            )
    return [
        "Transfer on 1,152 questions across 32 problems, with 96 sets in each view and 24 sets per family per view. All requires passing the same complete set under all three views. Gains and losses count individual views relative to Original. Rollback matched every token.",
        "",
        *table(
            "File/Valid/Correct/Reversals/Familiar/Words/Structure/All/Gained/Lost/Seconds",
            rows,
            1,
        ),
        *table("File/Family/Familiar/Words/Structure/All", summary, 2),
        *(
            [
                "Shared successes with the 120B teacher.",
                "",
                *table("File/Familiar/Words/Structure/All/Gained/Lost", paired, 1),
            ]
            if paired
            else []
        ),
    ]


def report():
    if not e.READY.is_file():
        return []
    verified = e.checked(verify=True)
    parent = e.before()[1]
    rows = []
    for arm, ref in [(e.BASE, parent), *verified.items()]:
        rows.append(
            row(
                arm,
                f"{ref['parameters'] + 2816:,}",
                f"{ref['bytes'] + 11280:,}",
                f"{parent['parameters'] - ref['parameters']:,}",
                f"{parent['bytes'] - ref['bytes']:,}",
            )
        )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#what-survives-deleting-one-more-block-from-the-201b-file). Each file removes the named block in original numbering. Counts include the residual connection. All surviving model and adapter tensors matched the original after renumbering.",
        "",
        *table("File/Parameters/Bytes/Parameters saved/Bytes saved", rows, 1),
        *commands(),
        *general(),
        *card.old.evidence_rows("physical deletion", actions.stage(), e.ORDER),
    ]
