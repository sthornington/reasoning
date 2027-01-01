"""Separate silent location, prefix-assisted copying, and complete decisions."""

import re

import dense_three_address_layout as layout
import dense_three_address_tools as tools
import dense_three_fifth_report as old
from dense_channel_report import table
from followups import row

t, f, br = tools.trial, tools.f, old.br
TITLE = "**Can a small learned connection copy from the requested record?**"


def milestones():
    yield f.READY
    yield t.marker(f.RESET)
    yield layout.marker(f.RESET)
    yield tools.stage().marker(f.RESET)


def targets():
    # Use only the answer form and unchanged measurement of the original subject.
    forms = {(q["name"], q["kind"]): q["ids"] for q in t.prior.commands()}
    for q, pos, values in list(t.pairs.examples())[72:]:
        y = forms[q["index"], q["gold"]].copy()
        (mag,) = re.findall(r"Maximum magnitude (\d)\.(\d)\.", q["user"])
        if (
            len(y) != 10
            or y[1] != 1032
            or y[5] != 1032
            or [y[6], y[8]] != [f.p.DIGIT + int(k) for k in mag]
            or y[-1] != 2
        ):
            raise ValueError("Mismatched answer template")
        y[2:5] = [f.p.DIGIT + int(k) for k in values[pos]]
        yield y


def held(raw, supplied, truth):
    if len(truth) % 3 or not truth:
        raise ValueError("Missing complete comparison")
    result = []
    for (a, _), (s, _), y in zip(raw, supplied, truth, strict=True):
        result.append(
            (
                a[0] == y[0],
                list(a[2:5]) == y[2:5],
                list(a) == y,
                list(s[:1]) == y[2:3],
                list(s[:3]) == y[2:5],
                list(s) == y[2:],
            )
        )
    counts = [sum(x) for x in zip(*result, strict=True)]
    for k in (2, 4):
        counts.append(
            sum(all(z[k] for z in result[i : i + 3]) for i in range(0, len(result), 3))
        )
    return counts


def generated():
    if not t.marker(f.RESET).is_file():
        return []
    t.checked(f.RESET)
    qs = t.b.confirm.questions()
    teacher = br.scoring.score(
        qs, t.b.confirm.study().teacher().checked(t.b.t.s.TEST)["rows"], t.b.t.KINDS
    )[1]
    rows, change, short, cost = [], [], [], []
    truth = list(targets())
    ref = t.word.deployment(t.word.PLUS)[1]
    for arm in f.ORDER[:-1]:
        items, sec, rss = t.checked(arm)
        rows.append(row(arm, *held(items[72:144], items[216:288], truth)))
        panel = items[288:]
        prev = sum(
            list(a) == q["ids"]
            for (a, _), q in zip(panel[:48], t.prior.commands(), strict=True)
        )
        cases = t.card.cases()
        change.append(
            row(
                arm,
                prev,
                *(
                    old.card.challenge(cases, group)[2]
                    for group in (panel[432:624], panel[624:])
                ),
                *old.cross(cases, panel[432:]),
            )
        )
        valid, _, hits = br.score(qs, br.decode(qs, panel[48:432]), teacher)
        if arm == f.BASE:
            before = hits
        short.append(
            row(
                arm,
                valid,
                *(
                    v
                    for u in br.scoring.UNITS[:3]
                    for v in old.change(hits[u], before[u])
                ),
            )
        )
        n = len(items) + len(t.b.d.source.repeats(len(items)))
        cost.append(
            row(
                arm,
                *old.card.unfinished(items)[:2],
                f"{1000 * sec / n:.2f}",
                f"{rss:.1f}",
            )
        )
    return [
        "After reloading each head, disabling the output gain reproduced 624 earlier replies. Restoring that control reproduced all 1,104. On 72 held-out name changes, Verdict and Number check the first token and the three number slots in the independent reply. Whole requires every token. First, Card and Suffix supply the verdict and space and check one digit, three digits or the entire remainder. Triples require success on all three names with identical records, out of 24.",
        "",
        *table(
            "Head/Verdict/Number/Whole/First/Card/Suffix/Whole triples/Card triples",
            rows,
            1,
        ),
        "Earlier counts whole commands on 48 previous histories. Last and First measure the requested number with the verdict supplied on 96 changed-number histories per order. Whole both requires independent commands in both orders. Card both requires the correct three digits after the supplied prefix in both orders. Eight requires all four number changes in both orders, out of 24 groups.",
        "",
        *table("Head/Earlier/Last/First/Whole both/Card both/Eight", change, 1),
        "Earlier reasoning panel. Valid covers 384 replies. Answers, reversals and four-prompt sets are restricted to the teacher’s 380, 188 and 92 successes. Gained and lost compare against zero output gain.",
        "",
        *table(
            "Head/Valid/Answers/Gained/Lost/Reversals/Gained/Lost/Four/Gained/Lost",
            short,
            1,
        ),
        f"The loaded model, adapter, bridge and copy head total {ref['parameters'] + 2816 + f.PARAMETERS:,} parameters and {ref['bytes'] + 11280 + f.BYTES:,} bytes. All controls use the same extra computation. Tokens and limits cover 1,104 requests. Elapsed time per prompt and peak process RSS in MiB include repeats. RSS does not measure full GPU memory.",
        "",
        *table("Head/Tokens/Limits/ms per request/RSS", cost, 1),
    ]


def report():
    if not f.READY.is_file():
        return []
    doc = f.checked()
    scores = [
        row(arm, *values[0][:2], *values[1]) for arm, values in doc["scores"].items()
    ]
    timing = doc["when"][1]
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-a-small-learned-connection-copy-from-the-requested-record). Each 72-prompt split contains 24 triples and 12 distinct names. Only the requested name changes within a triple. Direct scores the first digit at layer 12. Offset scores the name at layer 6 and advances 17 positions. Shifted trains on a different record. The highest scoring position anywhere in the prompt must land on the right digit. Restricted scores only the three candidates. First counts selections of the first record.",
        "",
        '<a id="can-a-small-learned-connection-copy-from-the-requested-record"></a>',
        "",
        *table("Head/Fit/Triples/Held/Triples/Restricted/First", scores, 1),
        f"On a separate timing diagnostic with correct prefixes, the output gate chose the intended digit slot on {timing[0]} of 72 opportunities, chose a wrong slot on {timing[1]} and fired on {timing[2]} of 684 other positions. These tests use stored activations. Independent generation is reported separately after rollback.",
        "",
        *generated(),
        *spacing(),
        *old.card.old.evidence_rows("the learned copy head", tools.stage(), f.ORDER),
    ]


def spacing():
    if not layout.marker(f.RESET).is_file():
        return []
    layout.checked(f.RESET)
    rows = []
    truth = list(targets())
    for arm in f.ORDER[:-1]:
        items = layout.checked(arm)[0]
        original = layout.groups(items, 0)[1]

        def copied(responses):
            return {
                i
                for i, ((a, _), y) in enumerate(zip(responses, truth, strict=True))
                if list(a[:3]) == y[2:5]
            }

        ref = copied(original)
        for i, tag in enumerate(layout.tags):
            a, b = layout.groups(items, i)
            measures = held(a, b, truth)
            hits = copied(b)
            rows.append(
                row(
                    arm,
                    tag,
                    measures[2],
                    measures[3],
                    len(hits),
                    len(hits - ref),
                    len(ref - hits),
                    measures[7],
                )
            )
    return [
        "Layout sensitivity on the same 72 held-out prompts. Each variant adds one token per record. After adds whitespace after the number, Early adds it after the exhibit description, Space adds it immediately before the number, and Word inserts the word number. All variants were retokenized. Every head reproduced the original 144 replies. Restoring zero gain reproduced all 720.",
        "",
        "Whole requires the independent command. All other scores supply the verdict and space. First checks one digit and Card checks all three. Gains and losses compare to that head’s original layout. Triples require all three names, out of 24.",
        "",
        *table("Head/Layout/Whole/First/Card/Gained/Lost/Triples", rows, 2),
    ]
