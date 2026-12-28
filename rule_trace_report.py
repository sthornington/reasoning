"""Summarize decision-position interventions by whole problem family."""

import random
from statistics import mean

import rule_trace as t
from followups import row
from rule_product_report import statistics

r = t.r


def domain(values, kind):
    j = r.DOMAINS.index(kind)
    return [v for i, v in enumerate(values) if i // 4 % 2 == j]


def results(ref, values):
    parsed = statistics(values)
    changes = [(a > 0, b > 0) for a, b in zip(ref, values, strict=True)]
    gained = sum(b and not a for a, b in changes)
    lost = sum(a and not b for a, b in changes)
    return (
        f"{mean(values):+.3f}",
        f"{mean(values) - mean(ref):+.3f}",
        parsed["hits"],
        gained,
        lost,
        parsed["complete"],
        parsed["shortcut"],
        parsed["constant"],
    )


def contrast(scores, kind, draws=2000):
    """A positive contrast means greater harm from removing the interaction."""
    terms = [domain(scores[k], kind) for k in ("interaction", "rule", "clues")]
    if not terms[0] or len(terms[0]) % 4 or len({len(x) for x in terms}) != 1:
        raise ValueError("Missing ablation or family")
    groups = [[mean(x[i : i + 4]) for i in range(0, len(x), 4)] for x in terms]
    values = list(zip(*groups, strict=True))

    def metric(rows):
        both, rule, clues = map(mean, zip(*rows, strict=True))
        return min(rule, clues) - both

    rng = random.Random(131235)
    dist = sorted(metric(rng.choices(values, k=len(values))) for _ in range(draws))
    return metric(values), dist[draws // 40], dist[-1 - draws // 40]


def reconstruction(values, task):
    idx = r.DOMAINS.index(task)
    rows = {k: v[idx::2] for k, v in values.items()}
    total = sum(rows["base"])
    a, b = rows[t.split.KEEP], rows[t.split.SVD]
    return [
        *(f"{1 - sum(rows[k]) / total:.2%}" for k in r.REDUCED),
        sum(x < y for x, y in zip(a, b, strict=True)),
        sum(x > y for x, y in zip(a, b, strict=True)),
    ]


def report():
    if not t.DONE.exists():
        return []
    lines, checks, geometry = [], [], []
    result = t.checked()
    for panel, data in result["scores"].items():
        for kind in r.DOMAINS:
            for layer, values in result["geometry"][panel].items():
                geometry.append(row(panel, kind, layer, *reconstruction(values, kind)))
            base = domain(data["base"]["full"], kind)
            for k, label in r.ADAPTERS.items():
                scores = data[k]
                lines.append(
                    row(
                        panel,
                        kind,
                        label,
                        "None",
                        *results(base, domain(scores["full"], kind)),
                    )
                )
                if k in r.FILES:
                    a, lo, hi = contrast(scores, kind)
                    checks.append(
                        row(panel, kind, label, f"{a:+.3f}", f"{lo:+.3f} to {hi:+.3f}")
                    )
                    for mode in t.MODES[1:]:
                        lines.append(
                            row(
                                panel,
                                kind,
                                label,
                                mode,
                                *results(
                                    domain(scores["full"], kind),
                                    domain(scores[mode], kind),
                                ),
                            )
                        )
    return [
        "### Do the reduced adapters preserve the interaction on other prompts?",
        "",
        "At each layer we apply all three rounded projections to the same inputs from the original adapter. The percentage is one minus the squared interaction error divided by the original squared interaction, pooling the 12 families within each task. Zero matches the error from omitting the adapter. Lower and higher count families where the interaction projection has lower or higher error than SVD. These measurements exclude changes at earlier layers.",
        "",
        "| Panel | Task | Layer | Interaction fit | Complement | SVD | Lower /12 | Higher /12 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *geometry,
        "",
        "### Does the adapter use the rule and clues together at the decision position?",
        "",
        "The [intervention](ACTIVATIONS.md#which-adapter-changes-actually-influence-the-answer) freezes each of four decision-position updates from the original adapter pass. Remove the part shared by the four versions, tracking the rule alone, tracking the clues alone or tracking both. Earlier positions keep their updates. A positive contrast means that removing the interaction reduced the average correct-token margin more than either single-factor removal. We take the smaller of the two differences after averaging and resample complete families 2,000 times for each descriptive interval.",
        "",
        "| Panel | Task | Adapter | Contrast | Paired 95% interval |",
        "|---|---|---|---:|---:|",
        *checks,
        "",
        "With no removal, changes are relative to the unedited recipient. With a removal, changes are relative to the same adapter at full strength. Decision removes all four adapter contributions at that position. Each margin compares just two tokens under the common prefix. Gains and losses count individual token preferences. Whole requires all four correct. Shortcut requires the maximum-count name or clue order on all four versions. Fixed requires always preferring the same answer.",
        "",
        "| Panel | Task | Adapter | Removed | Margin | Change | Right /48 | Gained | Lost | Whole /12 | Shortcut /12 | Fixed /12 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]
