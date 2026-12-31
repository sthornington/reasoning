"""Distinguish evidence repetition from a matched irrelevant lookup."""

import dense_route_identity as d
from dense_channel_report import table
from followups import row

START = "**Which repeated lookup affects the final decision?**"


def report():
    scores, pairs, costs, separate = [], [], [], []
    cases = d.cases()[1]
    for w in d.WIDTHS:
        if not d.marker(w).exists():
            continue
        (counts, hits), data = d.checked(w)
        costs.append(
            row(w, f"{sum(data['buffers'].values()):.2f}", f"{data['seconds']:.2f}")
        )
        for arm in d.ARMS:
            scores.append(row(w, arm[:-1], arm[-1], *counts[arm]))
            labels = {
                k: d.classify(q, reply, cat)
                for (k, q, cat, _), reply in zip(
                    cases, data["replies"][arm], strict=True
                )
            }
            verdict = {k for k, z in labels.items() if z[3]}
            cites = {k for k, z in labels.items() if z[2]}
            if verdict & cites != hits[arm]:
                raise ValueError("Wrong paired score")
            separate.append(
                row(
                    w,
                    arm[:-1],
                    arm[-1],
                    *(d.paired(q)[0] for q in (verdict, cites, hits[arm])),
                )
            )
        for z in "01":
            for ref in ("other", "short"):
                old, new = hits[ref + z], hits["target" + z]
                pairs.append(
                    row(
                        w,
                        z,
                        ref,
                        len(old & new),
                        len(new - old),
                        len(old - new),
                        48 - len(old | new),
                    )
                )
    if not scores:
        return []
    return [
        START
        + " [Design](ACTIVATIONS.md#does-the-identity-of-the-repeated-card-matter). The 48 synthetic questions use 12 new names, two measurement assignments and two opposite comparisons. Every history ends with the right web record. Target repeats the relevant card, Other repeats an irrelevant one at equal token length, and Short omits that call. Left gives the displayed budget. Extra counts further requests. Answers counts valid replies. Citations requires both the identifier and measurement. Correct requires citations and verdict. Comparisons and Assignments count both answers right within each pair out of 24. Complete requires all four per name out of 12.",
        "",
        *table(
            "File/Repeat/Left/Extra/Answers/Citations/Verdict/Correct/Comparisons/Assignments/Complete",
            scores,
            2,
        ),
        "Exploratory separation of opposite-question pairs. Verdict ignores citation accuracy. Citations ignores the verdict. Both requires the two together on both questions.",
        "",
        *table("File/Repeat/Left/Verdict/Citations/Both", separate, 2),
        "Paired changes from the reference history to Target on complete individual answers. The repeated Target condition with zero remaining calls reproduced all 48 replies.",
        "",
        *table("File/Left/Reference/Both/Gained/Lost/Neither", pairs, 3),
        "Logged buffers and elapsed batch times across all seven passes. These supplied observations do not test autonomous retrieval.",
        "",
        *table("File/MiB/Seconds", costs, 1),
    ]
