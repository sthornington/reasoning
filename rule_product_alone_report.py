"""Compare exact products, counterfactual pairs and transfer across prompts."""

import re

import rule_product_alone as a
from followups import row


def formatting(cases, replies):
    """Count occurrences of the correct number even in rejected or unfinished replies."""
    cutoffs = empty = no_digits = loose = extra = 0
    for (_, target), (text, _, done) in zip(cases, replies, strict=True):
        numbers = re.findall(r"[0-9]+", text)
        cutoffs += not done
        empty += not text.strip()
        no_digits += not numbers
        loose += target in numbers
        extra += target in numbers and not (done and text.strip() == target)
    return cutoffs, empty, no_digits, loose, extra


def digits(pair_set, replies):
    """Align both phrasings with the same operands. Never count a malformed numeral as a digit hit."""
    hits = hundreds = tens = units = malformed = 0
    no_carry = zero_failures = eligible = omit = add = 0
    questions = [(a, b + i) for a, b in pair_set for i in (0, 1)]
    for (x, y), (s, _, done) in zip(questions * 2, replies, strict=True):
        target = str(x * y)
        if len(target) != 3:
            raise ValueError("Expected a three-digit product")
        text = s.strip()
        carry = (x % 10) * (y % 10) // 10
        no_carry += carry == 0
        ok = done and text == target
        if ok:
            hits += 1
            continue
        zero_failures += carry == 0
        if not done or len(text) != 3 or not text.isascii() or not text.isdecimal():
            malformed += 1
            continue
        hundreds += text[0] != target[0]
        tens += text[1] != target[1]
        units += text[2] != target[2]
        if carry not in (0, 5):
            eligible += 1
            delta = (int(text[1]) - int(target[1])) % 10
            omit += delta == (-carry) % 10
            add += delta == carry
    return (
        hits,
        malformed,
        hundreds,
        tens,
        units,
        no_carry,
        zero_failures,
        eligible,
        omit,
        add,
    )


def with_work(scores):
    rows = []
    for arm in (*a.d.ROLES, *a.d.trade.ARMS):
        if arm not in scores or not a.d.marker(arm).exists():
            continue
        result = a.d.checked(arm)["check"]
        flags = a.read(a.d.marker(arm))["data"]["check"]
        completed = {i for i, (_, ok) in enumerate(flags) if ok}
        pairs = {j for j in range(a.COUNT) if {j * 2, j * 2 + 1} <= completed}
        if [len(completed), len(pairs)] != result[1:] or a.pairs()[0] != tuple(
            a.q.examples()[a.q.N :]
        ):
            raise ValueError("Unmatched products")
        for task, total, work in (
            ("replay", 64, completed),
            ("replay pairs", 32, pairs),
        ):
            alone = scores[arm][task]
            rows.append(
                row(
                    arm,
                    task,
                    total,
                    len(work & alone),
                    len(work - alone),
                    len(alone - work),
                    total - len(work | alone),
                )
            )
    if not rows:
        return []
    return [
        "The following diagnostic aligns identical operands and wording. Work supplies the expression and its hundreds digit in the work field and scores the next two digits and boundary. Alone asks for a finished integer from the question. The work field, length limit and completion criterion also change. A difference cannot be attributed solely to the first digit.",
        "",
        "| File | Test | Cases | Both | Work only | Alone only | Neither |",
        "|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    if not a.marker(a.s.TEACHER).exists():
        return []
    scores, rows, costs, edits, errors, forms = {}, [], [], [], [], []
    for arm in a.ARMS:
        if not a.marker(arm).exists():
            continue
        tested, data = a.checked(arm)
        scores[arm] = tested["direct"]
        if arm == a.s.TEACHER:
            direct, thinking = tested["direct"], tested["deliberating"]
        for mode, panel in tested.items():
            rec = data["runs"][mode]
            raw = rec["replies"]
            breakdown = digits(a.pairs()[1], raw[2 * a.COUNT :])
            if breakdown[0] != len(panel["new"]) + len(panel["wording"]):
                raise ValueError("Mismatched product breakdown")
            errors.append(row(arm, mode, *breakdown))
            start = 2 * a.COUNT
            fmt = formatting(a.cases()[start:], raw[start:])
            if fmt[3] - fmt[4] != breakdown[0]:
                raise ValueError("Incorrect reply format counts")
            forms.append(row(arm, mode, *fmt))
            costs.append(
                row(
                    arm,
                    mode,
                    sum(n for _, n, _ in raw),
                    sum(not done for _, _, done in raw),
                    f"{rec['seconds']:.2f}",
                    f"{sum(data['buffers'].values()):,.2f}"
                    if "buffers" in data
                    else "—",
                )
            )
            for skill, hits in panel.items():
                n = 2 * a.COUNT if skill in a.PARTS else a.COUNT
                rows.append(
                    row(
                        arm,
                        mode,
                        skill,
                        n,
                        len(hits),
                        len(hits & direct[skill]),
                        len(direct[skill] - hits),
                        len(hits - direct[skill]),
                        len(hits & thinking[skill]),
                        len(thinking[skill] - hits),
                        len(hits - thinking[skill]),
                    )
                )
    for target, control in (
        ("product-high", "shield"),
        ("product-high", "product-low"),
        ("grow-high", "shield"),
        ("grow-high", "grow-low"),
        ("product-high", "grow-high"),
        ("eighth-own", "shield"),
        ("eighth-own", "eighth-permuted"),
        ("eighth-own", "eighth-source"),
        *((name, ref) for name, refs in a.d.trade.CONTROLS.items() for ref in refs),
        *((name, ref) for name, refs in a.d.choice.CONTROLS.items() for ref in refs),
        *(
            (name, ref)
            for s in (
                *a.d.budget.STUDIES,
                a.d.local,
                a.d.handoff,
                a.d.mix,
                a.d.center,
                a.d.contrast,
                *a.d.port.STUDIES,
                *a.d.groups.STUDIES,
                *a.d.gates.STUDIES,
                a.d.pull,
                a.d.sites,
                a.d.slope,
                a.d.calc,
                a.d.tradeoff,
                a.d.paired,
                a.d.spaces,
                a.d.math_guard,
                a.d.compact,
                a.d.compact_math,
            )
            for name, refs in s.CONTROLS.items()
            for ref in refs
            if ref != "slice"
        ),
    ):
        if target in scores and control in scores:
            for skill, x in scores[target].items():
                y = scores[control][skill]
                edits.append(
                    row(target, control, skill, len(x - y), len(y - x), len(x & y))
                )
    return [
        "### Can the model multiply without a supplied digit?",
        "",
        "The [independent test](ACTIVATIONS.md#can-the-exported-copies-multiply-without-a-supplied-digit) gives only the question. Replay reuses the checked products. New uses disjoint factor pairs and Wording repeats the new set with a paraphrase. Both wordings requires all four answers per pair. Direct allows 24 tokens with model-specific answer formatting. The 120B teacher also has a 768-token deliberating run. Kept, missed and added refer to each teacher setting separately.",
        "",
        "| File | Mode | Test | Total | Solved | Kept direct | Missed direct | Added direct | Kept deliberating | Missed deliberating | Added deliberating |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "The following comparisons use the same short allowance on both sides. Gains and losses refer to the first file relative to the second.",
        "",
        "| File | Reference | Test | Gained | Lost | Shared successes |",
        "|---|---|---|---:|---:|---:|",
        *edits,
        "",
        *with_work(scores),
        "This exploratory diagnostic counts 128 responses to 64 fresh products across both phrasings. The digit columns count errors among well-formed three-digit responses and can overlap. Zero counts prompts with no carry from multiplying the units digits. Misses counts all failures among them. Eligible counts wrong three-digit responses with a carry other than zero or five. Omit and Double check whether the predicted tens digit matches dropping the carry or adding it twice. Zero and five give indistinguishable predictions for those two errors. Agreement alone cannot establish how the model calculated.",
        "",
        "| File | Mode | Correct | Malformed | Hundreds | Tens | Units | Zero | Misses | Eligible | Omit | Double |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *errors,
        "",
        "Across the same 128 replies, Contains counts any occurrence of the correct product as a whole run of ASCII digits. Extra counts occurrences in replies that failed the strict test. This permissive check can credit guesses or several numbers. The deployment score still requires a finished answer with only the requested integer. Empty includes blank space and is also counted in No digits.",
        "",
        "| File | Mode | Cutoffs | Empty | No digits | Contains | Extra |",
        "|---|---|---:|---:|---:|---:|---:|",
        *forms,
        "",
        "Seconds include request preparation and inference for all 192 questions after loading. Student buffers are reported allocations. The teacher uses a different engine.",
        "",
        "| File | Mode | Tokens | Cutoffs | Seconds | MiB |",
        "|---|---|---:|---:|---:|---:|",
        *costs,
        "",
    ]
