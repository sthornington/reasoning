"""Decision coverage and diagnostic comparisons for the compact scale fits."""

from statistics import mean

import dense_decision_fit as d
from followups import row

pos = d.pos


def coverage():
    rows = []
    for split, sample in zip(("Fit", "Check"), d.f.lessons(), strict=True):
        for name, stat in pos.coverage(sample).items():
            rows.append(
                row(
                    split,
                    name,
                    stat["pairs"],
                    stat["first even"],
                    stat["answer even"],
                    stat["answer decision"],
                    stat["answer nearby"],
                    stat["positions"],
                    stat["moved"],
                )
            )
    return [
        "### Did the sampled tokens include the answer change?",
        "",
        "Each number from First through Nearby counts pairs with both target positions selected. First uses the first differing continuation token. Answer uses the first differing final answer token. The first two columns use the original even spacing. Decision and Nearby use the [matched replacements](ACTIVATIONS.md#did-the-scale-fit-see-the-token-that-distinguishes-the-answers) and show final answer coverage. The command control has identical replies and uses the first action token throughout. Positions and Replaced count individual tokens in each split.",
        "",
        "| Split | Skill | Pairs | First | Answer | Decision | Nearby | Positions | Replaced |",
        "|---|---|" + "---:|" * 7,
        *rows,
        "",
        "Even spacing gives no direct loss or accuracy measurement at any distinguishing final answer token in the arithmetic, ordering and logic pairs. Other sampled positions may still teach the same skill indirectly. Neither the act of sampling a position nor a correct prediction on a supplied history establishes independent performance.",
        "",
    ]


def total(scores):
    return sum(
        n == 2
        for name in ("arithmetic", "ordering")
        for n, _ in scores[name + " answer"]
    )


def report():
    out = coverage()
    rows = []
    verdict = []
    for k in d.f.CUTS:
        if not d.marker(k).exists():
            continue
        scores = d.records(k)["scores"]
        for arm in d.METHODS:
            for name in pos.ORDER:
                for stage in d.STAGES[:1] if name in pos.ORDER[:2] else d.STAGES:
                    items = scores[arm][name + " " + stage]
                    gap = (
                        "—"
                        if name == "command"
                        else f"{mean(delta for _, delta in items) / 2:.3f}"
                    )
                    rows.append(
                        row(
                            k,
                            arm,
                            name,
                            stage,
                            len(items),
                            sum(n == 2 for n, _ in items),
                            sum(n for n, _ in items),
                            gap,
                        )
                    )
        counts = [total(scores[arm]) for arm in d.METHODS]
        verdict.append(
            row(k, *counts, "yes" if counts[2] > max(counts[1], counts[3]) else "no")
        )
    if rows:
        out.extend(
            [
                "### Did changing the sampled positions improve numerical answers?",
                "",
                "Count pairs where the distinguishing final answer token won over the vocabulary for both examples. Six arithmetic and two ordering pairs have verified preceding work supplied. A win requires more correct pairs with Decision than with both Even and Nearby. Removing the interventions restored the original predictions. Reloading the exported files reproduced the interventions.",
                "",
                "| Cut | Bare | Even | Decision | Nearby | Win |",
                "|---|---:|---:|---:|---:|---|",
                *verdict,
                "",
                "First supplies only the continuation shared up to the first divergence. Answer supplies the verified work. Crossed replaces it with the paired question’s work. Empty removes it. Each answer test keeps the common final answer prefix. The work itself may reveal the answer. Both counts pairs solved on both sides. Hits counts correct individual tokens. Margin averages the logit advantage of the expected token over the other example’s token. Stable commands have no alternative.",
                "",
                "| Cut | File | Skill | Context | Pairs | Both | Hits | Margin |",
                "|---|---|---|---|" + "---:|" * 4,
                *rows,
                "",
            ]
        )
    return out
