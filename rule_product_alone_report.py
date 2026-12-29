"""Compare exact products, counterfactual pairs and transfer across prompts."""

import rule_product_alone as a
from followups import row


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
    scores, rows, costs, edits = {}, [], [], []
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
        "Seconds include request preparation and inference for all 192 questions after loading. Student buffers are reported allocations. The teacher uses a different engine.",
        "",
        "| File | Mode | Tokens | Cutoffs | Seconds | MiB |",
        "|---|---|---:|---:|---:|---:|",
        *costs,
        "",
    ]
