"""Aggregate margin, paired recovery and model costs for the restoration experiment."""

from statistics import correlation, mean

import rule_handoff_files as study
from followups import row

h = study.h


def hits(rows):
    return {
        j
        for j, (a, b) in enumerate(zip(rows[::2], rows[1::2], strict=True))
        if a[2] and b[2]
    }


def gap(rows):
    return mean(v[1] for v in rows)


def breakdown(rows):
    """Each direction has two consecutive pairs without and with a distractor."""
    wins = hits(rows)
    empty = {j // 2 for j in wins if j % 2 == 0}
    other = {j // 2 for j in wins if j % 2 == 1}
    return len(empty), len(other), len(empty & other)


def agreement(reference, other):
    def ranks(values):
        ordered = sorted(values.values())
        return [
            mean(i for i, v in enumerate(ordered) if v == values[k])
            for k in sorted(reference)
        ]

    return correlation(ranks(reference), ranks(other))


def summary(v, wide):
    return [
        int(sum(x[2] for x in v[::2])),
        int(sum(x[2] for x in v[1::2])),
        len(hits(v)),
        len(hits(v) & hits(wide)),
    ]


def trace_report():
    if not h.DONE.is_file():
        return []
    data = h.checked()
    cut = h.drops(study.r.SOURCE.records())
    effects = {label: h.step_scores(table, cut) for label, table in data.items()}
    rows = []
    paired = []
    for label, table in data.items():
        wide = table["0"]["Tail"]
        for n in h.boundaries(cut):
            states = table[str(n)]
            p, last, other, t = (states[k] for k in h.MODES)
            paired.append(row(label, n, *breakdown(p), *breakdown(last), *breakdown(t)))
            rows.append(
                row(
                    label,
                    n,
                    *summary(p, wide),
                    *summary(t, wide),
                    len(hits(last)),
                    len(hits(other)),
                    f"{gap(last) - gap(other):+.3f}",
                    f"{gap(p):+.3f}",
                    f"{gap(t):+.3f}",
                )
            )
    order = sorted(effects["Select"], key=lambda i: (-effects["Select"][i], i))
    check, repeat = (agreement(effects["Select"], effects[k]) for k in h.PANELS[1:])
    return [
        "### Where can the two widths exchange hidden states?",
        "",
        f"Spearman rank correlation with Select was {check:.3f} for Check and {repeat:.3f} for Reworded. These are descriptive correlations for the same cuts. Reworded shares the Check decisions.",
        "",
        "The [boundary experiment](ACTIVATIONS.md#at-which-depth-can-the-reduced-model-still-use-the-wider-computation) measures the first command token on 24 matched pairs per sample. Select and Check use different database keys. Reworded changes the Check wording. The eight unchanged layers have no separate step.",
        "",
        "This first table sorts the 18 narrowed layers by their average effect on Select. Each effect averages the change in the required token's gap over the strongest competitor when restoring this layer with all earlier layers already wide and with all later layers already wide. Layer numbers start at zero. An effect can depend on how many groups a layer lost.",
        "",
        "| Layer | Groups removed | Adapter | Select | Check | Reworded |",
        "|---:|---:|---|---:|---:|---:|",
        *(
            row(
                i,
                cut[i],
                "Yes" if i in study.r.a.SITES else "No",
                *(f"{effects[k][i]:+.4f}" for k in h.PANELS),
            )
            for i in order
        ),
        "",
        "Depth counts layers already processed. Prefix uses the wider file up to that depth, Tail uses it afterwards. Each group of four columns counts database and web openings, pairs with both openings right, and pairs shared with the wider file. Last gives the reduced file only the wider state at the last prompt position. Swap applies the difference from the paired display instead. Last and Swap count correct pairs. The final columns give the difference in average gaps for Last versus Swap and the mean gaps for Prefix and Tail in logits.",
        "",
        "| Sample | Depth | Prefix DB | Web | Both | Shared | Tail DB | Web | Both | Shared | Last | Swap | Last − Swap | Prefix gap | Tail gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Each decision has four displays, with and without a card and with and without an unrelated measurement. Empty and Other count correct switches on the 12 decisions without and with that measurement. Four counts decisions correct on all four displays. Each column counts initial tokens only.",
        "",
        "| Sample | Depth | Prefix empty | Other | Four | Last empty | Other | Four | Tail empty | Other | Four |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *paired,
        "",
    ]


def files_report():
    if not study.DONE.is_file():
        return []
    data = study.checked()
    tests = data["controls"] | {k: v["tests"] for k, v in data["files"].items()}
    layouts = data["layouts"]
    cut = h.drops(study.r.SOURCE.records())
    sizes = []
    for k, v in data["files"].items():
        back = [i for i, n in enumerate(layouts[k]) if n < cut[i]]
        extra = [i for i, n in enumerate(layouts[k]) if n > cut[i]]
        sizes.append(
            row(
                k,
                ", ".join(map(str, back)),
                ", ".join(map(str, extra)) or "—",
                f"{v['parameters']:,}",
                f"{v['bytes']:,}",
                f"{v['adapter']:,}",
            )
        )
    rows = []
    for sample in h.PANELS:
        wide = tests["during"]["actions"][sample]
        for name, values in tests.items():
            v = values["actions"][sample]
            rows.append(
                row(
                    sample,
                    name,
                    *summary(v, wide),
                    len(hits(wide) - hits(v)),
                    len(hits(v) - hits(wide)),
                    f"{gap(v):+.3f}",
                )
            )
    skill_rows = []
    for sample in study.b.STAGES:
        for name, values in tests.items():
            now = values["answers"][sample]
            base = tests[study.PARENT]["answers"][sample]
            changes = [study.b.choice.change(base[k], now[k]) for k in study.b.SKILLS]
            skill_rows.append(
                row(
                    sample,
                    name,
                    *(len(study.b.choice.hits(now[k])) for k in study.b.SKILLS),
                    sum(x[0] for x in changes),
                    sum(x[1] for x in changes),
                )
            )
    return [
        "### Which weights did the two restoration orders select?",
        "",
        "The [physical edits](ACTIVATIONS.md#can-two-restoration-orders-guide-the-placement-of-the-same-number-of-weights) keep all the original packed codes of the surviving channels. Depth reallocates 54 groups at fixed cost. Half returns 117 groups. High favors the largest measured effects within each group of comparable layers. Low reverses the ranking. Bytes include the adapter.",
        "",
        "| File | Layers restored | Extra cuts | Parameters | Bytes | Adapter bytes |",
        "|---|---|---|---:|---:|---:|",
        *sizes,
        "",
        "Payment tests the six extra cuts together with no restoration. Unpaid restores only the three chosen layers. These are diagnostic computations. Only Depth and Half have new standalone files. The first tokens on the paired displays must both be correct. Shared, Lost and New compare identical pairs with During, the wider student.",
        "",
        "| Sample | File | DB /24 | Web /24 | Pairs /24 | Shared | Lost | New | Gap |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Each skill has eight responses per sample. Every predicted token including stop must match when the preceding correct tokens are supplied. Logic, riddles, arithmetic and ordering also supply the prior work. Gained and Lost compare with the original isolated parent on the same 48 responses. These scores cannot establish independent generation.",
        "",
        "| Sample | File | Products | Tools | Logic | Riddles | Arithmetic | Ordering | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *skill_rows,
        "",
    ]


def report():
    return trace_report() + files_report()
