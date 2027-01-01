"""Report coordinated decisions, reversed judgments and independent search trajectories."""

import dense_three_address_report as previous
import dense_three_compare_tools as tools
import dense_three_route_fit_report as actions
from dense_channel_report import table
from followups import row

t, e, br = tools.trial, tools.e, previous.br
c = t.c
TITLE = "**Can a learned comparison make the shorter student finish a decision?**"


def milestones():
    yield e.READY
    yield t.marker(e.CROSS)
    yield t.marker(e.RESET)
    yield tools.stage().marker(e.RESET)


def scores(items, truth):
    if len(items) != len(truth) or not items or len(items) % 8:
        raise ValueError("Incomplete sign reversals")
    verdict, full, fields = set(), set(), set()
    for i, ((tok, _), y) in enumerate(zip(items, truth, strict=True)):
        if len(y) != 10 or y[-1] != 2 or not tok:
            raise ValueError("Invalid target")
        if tok[0] == y[0]:
            verdict.add(i)
        if list(tok[1:]) == y[1:]:
            fields.add(i)
        if list(tok) == y:
            full.add(i)

    def paired(hits):
        return [
            len(hits),
            *(
                sum(i in hits and i + 1 in hits for i in range(start, len(items), 4))
                for start in (0, 2)
            ),
            sum(set(range(i, i + 8)) <= hits for i in range(0, len(items), 8)),
        ]

    return paired(verdict) + [len(fields)] + paired(full)


def histories(items):
    panel = list(c.s.panel())[384:]
    if len(items) != len(panel):
        raise ValueError("Wrong history set")
    good = set()
    for i, ((tok, text), q) in enumerate(zip(items, panel, strict=True)):
        if tok[-1] == 2 and text.strip() == c.cmd.command(q):
            good.add(i)
    earlier = 0
    for q in t.base.prior.commands():
        i = q["index"] - 384
        hit = list(items[i][0]) == q["ids"]
        if hit != (i in good):
            raise ValueError("Text and token command differ")
        earlier += hit
    return [
        earlier,
        len(good),
        *(sum(panel[i]["gold"] == tag for i in good) for tag in e.TAGS),
        sum(set(range(i, i + 4)) <= good for i in range(0, 384, 8)),
    ]


def changed(items):
    if len(items) != 264:
        raise ValueError("Wrong position panel")
    truth = [x[2] for x in t.base.card.cases()]
    both = [
        list(a[0]) == y and list(b[0]) == y
        for a, b, y in zip(items[:96], items[96:192], truth, strict=True)
    ]
    triples = [
        list(a[0]) == y for a, y in zip(items[192:], previous.targets(), strict=True)
    ]
    return [
        sum(both),
        sum(all(both[k : k + 4]) for k in range(0, 96, 4)),
        sum(triples),
        sum(all(triples[k : k + 3]) for k in range(0, 72, 3)),
    ]


def generated():
    if not t.marker(e.CROSS).is_file():
        return []
    final = t.marker(e.RESET).is_file()
    if final:
        t.checked(e.RESET)
    qs = t.b.confirm.questions()
    goal = br.scoring.score(
        qs, t.b.confirm.study().teacher().checked(t.b.t.s.TEST)["rows"], t.b.t.KINDS
    )[1]
    truth = [y for _, y in c.checked()[c.TRAIN :]]
    paired, other, reason, cost = [], [], [], []
    for name in e.ORDER[:-1] if final else e.ORDER[:3]:
        items, sec, rss = t.checked(name)
        paired.append(row(name, *scores(items[:192], truth)))
        other.append(row(name, *histories(items[192:576]), *changed(items[576:840])))
        valid, _, hit = br.score(qs, br.decode(qs, items[840:]), goal)
        if name == e.BASE:
            before, reference = hit, items[840:]
        different = sum(a != b for a, b in zip(items[840:], reference, strict=True))
        reason.append(
            row(
                name,
                different,
                valid,
                *(
                    v
                    for u in br.scoring.UNITS[:3]
                    for v in previous.old.change(hit[u], before[u])
                ),
            )
        )
        n = t.N + len(t.b.d.source.repeats(t.N))
        cost.append(
            row(
                name,
                *previous.old.card.unfinished(items)[:2],
                f"{1000 * sec / n:.2f}",
                f"{rss:.1f}",
            )
        )
    ref = t.base.word.deployment(t.base.word.PLUS)[1]
    return [
        (
            "All 1,224 replies matched after restoration. "
            if final
            else "Interim results before the reversed-sign control and restoration. "
        )
        + "The zero-gain control reproduced all 696 previous replies. No command prefixes were supplied. The new 192 prompts use different names from training and larger numerical changes. Verdict checks the first token. Remainder checks all subsequent tokens including termination. Whole requires both. Reading and Threshold require both sides of each change, out of 48 pairs each. Eight requires all changes and both instruction directions, out of 24 groups.",
        "",
        *table(
            "Head/Verdict/Reading/Threshold/Eight/Remainder/Whole/Reading/Threshold/Eight",
            paired,
            1,
        ),
        "Earlier counts exact commands on 48 previous histories. All covers 384 histories on the same subjects with 96 per command type. Four requires all four initial evidence states, out of 48 groups. Order requires the correct independent command in both layouts on 96 changed-number histories. Eight requires all four number changes in both layouts, out of 24 groups. Name counts whole commands on 72 one-name changes. Triples require all three names, out of 24 groups.",
        "",
        *table(
            "Head/Earlier/All/FACT/WEB/YES/NO/Four/Order/Eight/Name/Triples", other, 1
        ),
        "Earlier reasoning panel. Changed and Valid cover 384 short replies. Gains and losses compare with zero gain among the 120B teacher’s 380 answers, 188 reversals and 92 complete sets.",
        "",
        *table(
            "Head/Changed/Valid/Answers/Gained/Lost/Reversals/Gained/Lost/Four/Gained/Lost",
            reason,
            1,
        ),
        f"All heads use {ref['parameters'] + 2816 + e.PARAMETERS:,} parameters and {ref['bytes'] + 11280 + e.BYTES:,} bytes with the base model, adapter and bridge. This count excludes runner code. Tokens and limits count 1,224 requests. Mean decoding time per request and peak process RSS in MiB include repeats. RSS does not measure total GPU memory.",
        "",
        *table("Head/Tokens/Limits/ms per request/RSS", cost, 1),
    ]


def report():
    if not e.READY.is_file():
        return []
    a, b, d, *fit = e.checked()["stats"]
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-a-learned-comparison-make-the-shorter-student-finish-a-decision). Zero disables the extra head. Direct reads the verdict in one projection. Compare combines the learned instruction direction with a learned difference between two selected spans. Reverse negates the difference. The custom decoder knows the output vocabulary and field widths. It receives no answers, candidate positions or numeric parser.",
        "",
        '<a id="can-a-learned-comparison-make-the-shorter-student-finish-a-decision"></a>',
        "",
        f"On stored features of other subjects, the action type was correct on {a} of 384 openings, the next field or stop on {b} of 372 supplied prefixes, and the instruction direction on {d} of 384 openings. Training checks found {fit[0]} of 24 names, {fit[1]} of 24 months, {fit[2]} of 96 thresholds and {fit[3]} of 96 readings. The comparison sign was correct on {fit[4]} of 192 training prompts at the labeled positions.",
        "",
        *generated(),
        *actions.evidence_rows("the learned comparison", tools.stage(), e.ORDER),
    ]
