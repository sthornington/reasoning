"""Aggregate supplied-action controls and earlier independent outcomes."""

import dense_route_duplicate as d
from dense_channel_report import table
from followups import row

START = "**Does the student need to repeat the card lookup?**"


def report():
    refs, scores, pairs = [], [], []
    for w in d.j.WIDTHS:
        if not d.marker(w).is_file():
            continue
        (before, results, hits), data = d.checked(w)
        refs.append(
            row(
                w,
                *before,
                f"{sum(data['buffers'].values()):.2f}",
                f"{data['seconds']:.2f}",
            )
        )
        for m, (dup, counter) in d.CONDITIONS.items():
            scores.append(row(w, m, "yes" if dup else "no", counter, *results[m]))
        for left, right in (
            ("both", "web"),
            ("both", "zero"),
            ("one", "web"),
            ("web", "zero"),
            ("one", "both"),
        ):
            a, b = hits[left], hits[right]
            pairs.append(
                row(w, left, right, len(a & b), len(b - a), len(a - b), 24 - len(a | b))
            )
    if not refs:
        return []
    return [
        START
        + " [Protocol](ACTIVATIONS.md#is-a-redundant-lookup-doing-useful-work). The 120B teacher made the right web request immediately in all 24 cases. Joint at both widths first repeated an available fact and scored zero under the minimal rule. Reached counts original two-call histories with both correct requests. Changed counts replies differing from the original on those histories. Cited counts correct original decisions allowing the redundant request. Each new two-call control reproduced every reply on repeat. Time and buffer totals include all diagnostic conditions.",
        "",
        *table("Width/Reached/Changed/Cited/MiB/Seconds", refs, 1),
        "All supplied histories end with the right web observation. Extra counts an additional lookup. Answers counts valid final replies. Citations requires both correct citations. Verdict measures the yes or no decision alone. Correct requires both. Pairs requires both comparisons for a name. Gains and losses compare with the original cited decisions. Supplied replies do not earn autonomous credit.",
        "",
        *table(
            "Width/Condition/Duplicate/Left/Extra/Answers/Citations/Verdict/Correct/Pairs/Gained/Lost",
            scores,
            3,
        ),
        "Each change compares fully correct replies on the same questions. The two natural histories are Both and Web. Zero and One change only the visible counter from Web and Both respectively.",
        "",
        *table("Width/From/To/Both correct/Gained/Lost/Neither", pairs, 3),
    ]
