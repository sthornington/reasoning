"""Summarize the protected arithmetic edits without recording any prompts."""

from statistics import fmean

import rule_math_guard as g
from followups import row


def summary(rows):
    digits = list(zip(*rows, strict=True))
    solved = [all(r) for r in rows]
    pairs = sum(a and b for a, b in zip(solved[::2], solved[1::2], strict=True))
    return [*(sum(c) for c in digits), sum(solved), pairs]


def changes(prior, current, direct, deliberating):
    """Compare exact decisions. The teacher budgets can solve different cases."""
    return [
        len(current),
        len(current - prior),
        len(prior - current),
        len((prior & direct) - current),
        len((prior & deliberating) - current),
        len(deliberating - current),
    ]


def retention():
    import rule_anchor_report as anchor
    import rule_product_alone as products
    import rule_transfer_work as work

    t = anchor.trial
    if (
        not t.marker(g.PARENT, "direct").exists()
        or not products.marker(g.PARENT).exists()
    ):
        return []
    convert, direct, fields = anchor.headings("direct")
    longer = convert(work.work.target(work.work.MODE))
    teacher = products.checked(products.s.TEACHER)[0]
    contexts = [
        (
            "Products",
            teacher["direct"]["both wordings"],
            teacher["deliberating"]["both wordings"],
        ),
        *((f, direct[f][1], longer[f][1]) for f in fields),
    ]

    def scores(arm):
        current = convert(t.checked(arm, "direct")[0])
        return (
            products.checked(arm)[0]["direct"]["both wordings"],
            *(current[f][1] for f in fields),
        )

    high = scores(g.PARENT)
    results = []
    for arm in (g.PARENT, *g.p.ARMS[1:], *g.ARMS):
        if not (t.marker(arm, "direct").exists() and products.marker(arm).exists()):
            continue
        current = high if arm == g.PARENT else scores(arm)
        for (label, short, long), old, now in zip(contexts, high, current, strict=True):
            results.append(row(arm, label, *changes(old, now, short, long)))
    return [
        "### Did the same searches and calculations survive together?",
        "",
        "Every row uses 24 tokens per action for the student. Compare with paired-high on the same 32 product pairs under both wordings, 192 searches and 48 readings. Lost 24 and Lost 768 count the subset of High's losses also solved by the teacher under the indicated budget. Missed 768 counts all successes of the longer-budget teacher missing from the file. This last comparison uses unequal budgets.",
        "",
        "The paired files are retrospective controls. The [arithmetic prediction](ACTIVATIONS.md#can-a-protected-arithmetic-update-keep-the-recovered-searches) requires math-throughout to add product pairs and have zero Lost 24 on products and searches. That diagnostic alone falls short of full conservation.",
        "",
        "| File | Test | Solved | Gained | Lost | Lost 24 | Lost 768 | Missed 768 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
    ]


def report():
    if not g.DONE.is_file():
        return []
    data = g.records()
    files = data["files"]
    base = files[g.READ]
    held, updates, tools = [], [], []
    for name, records in [
        (g.mix.WIDE, data["wide"]),
        (g.PARENT, data["start"]),
        *((k, files[k]["held"]) for k in g.ARMS),
    ]:
        for key in g.FORMATS:
            held.append(row(name, key, *summary(records[key])))
    for name in g.ARMS:
        record = files[name]
        norms, leakage = zip(*record["geometry"], strict=True)
        ratios = [
            abs(x / y[0] - 1) for x, y in zip(norms, base["geometry"], strict=True)
        ]
        changes = [f"{fmean(norms):.5f}", f"{max(ratios):.3%}", f"{fmean(leakage):.3%}"]
        history = record["losses"]
        losses = (
            [f"{fmean(x):.5f}" for x in zip(*history, strict=True)]
            if history
            else ["–", "–"]
        )
        updates.append(row(name, *changes, *losses))
    for name, record in [(g.PARENT, data), *files.items()]:
        for key in g.PROBES:
            tools.append(row(name, key, *record["tools"][key]))
    return [
        "### Can a protected arithmetic update survive export?",
        "",
        f"The [five edits](ACTIVATIONS.md#can-a-protected-arithmetic-update-keep-the-recovered-searches) retain High's {base['parameters']:,} parameters and {base['bytes']:,} deployment bytes. Joint changes both adapter factors. Read changes only the input factor. After and Permuted project that same change away from the tool activations or a shuffled basis and restore its strength. Throughout projects after every update. All five reloaded their weights and predictions. Both rollback checks passed.",
        "",
        f"Each basis uses {data['prefixes']:,} distinct prefixes at a single layer. Size is the mean Frobenius norm of the effective weight change across the sixteen layers. Mismatch is the largest relative difference from Read in any layer. Inside is the mean fraction of the change in the original protected span, measured by norm. Losses average 64 updates. The projected copies reuse Read's fit.",
        "",
        "| File | Size | Mismatch | Inside | Digit loss | KL from During |",
        "|---|---:|---:|---:|---:|---:|",
        *updates,
        "",
        "Earlier digits are supplied. Each context has 64 reserved products. Direct starts just after the space in the response. Expression starts after the equals sign in a supplied calculation. A pair needs both three-digit products. During is the wider intermediate teacher.",
        "",
        "| File | Context | Hundreds | Tens | Ones | All digits | Pairs /32 |",
        "|---|---|---:|---:|---:|---:|---:|",
        *held,
        "",
        "On the 24 protected and 72 reserved tool prompts, count next-token predictions before and after the edit with earlier correct tokens supplied. Gained and lost refer to individual tokens relative to High. Changed includes wrong answers replaced by different wrong answers. Complete requires all tokens of a single action. Independent generation is measured separately.",
        "",
        "| File | Set | Tokens | High correct | Now correct | Gained | Lost | Changed | Complete |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *tools,
        "",
    ]
