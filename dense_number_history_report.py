"""Report complete answers and remaining losses under externally supplied lookups."""

import dense_card_report as r
import dense_number_history as h
from followups import row


def describe(results):
    rows = []
    shared = []
    for arm, (stats, solved, support, answers, original) in results.items():
        pairs = r.pairs(solved)
        supplied = r.pairs(support)
        previous = r.pairs(original)
        if not previous <= pairs <= supplied:
            raise ValueError("Lost a solved question")
        yes = sum(
            answers[tag, (name, case, True)]
            == answers[tag, (name, case, False)]
            == "YES"
            for tag, name, case in supplied
        )
        rows.append(
            row(
                arm,
                stats["reached"],
                len(original),
                len(solved),
                stats["wrong"],
                stats["citation"],
                stats["other"],
                len(previous),
                len(pairs),
                len(supplied),
                yes,
            )
        )
        for ref in (h.u.D, h.u.UNION):
            if ref not in results or ref == arm:
                continue
            earlier = r.pairs(results[ref][1])
            shared.append(
                row(
                    arm,
                    ref,
                    len(pairs & earlier),
                    len(pairs - earlier),
                    len(earlier - pairs),
                )
            )
    lines = [
        "In the [supplied-call control](ACTIVATIONS.md#when-the-lookups-are-supplied-can-the-file-finish-the-same-searches) every file receives exactly the required tool history on all 192 searches. Reached counts the natural paths that got that far with the exact calls. Each next action on those paths and all 48 original readings must repeat. Supplied requires the correct full answer on the very next action. Wrong counts a wrong verdict with both citations correct. Citation includes any answer with an incorrect citation. Other covers another lookup or a missing or malformed answer. Supported pairs have both citations right twice.",
        "",
        "| File | Reached | Autonomous | Supplied | Wrong | Citation | Other | Original pairs | Supplied pairs | Supported pairs | YES twice |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    if shared:
        lines.extend(
            [
                "Compare complete supplied pairs on the same 96 problems. These gains and losses concern the final decision only.",
                "",
                "| First | Second | Both solved | Gained | Lost |",
                "|---|---|---:|---:|---:|",
                *shared,
                "",
            ]
        )
    return lines


def report():
    results = {k: h.checked(k) for k in h.ORDER if h.marker(k).exists()}
    return describe(results) if results else []
