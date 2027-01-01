"""Report factor location separately from causal tests and generation."""

import dense_three_evidence_axes as a
from dense_channel_report import table
from followups import row

TITLE = "**Which blocks represent the evidence needed for a search decision?**"
ANCHOR = "which-blocks-represent-the-evidence-needed-for-a-search-decision"


def milestones():
    for c in a.CUTS:
        yield a.marker(c)


def site(j):
    return "Final FFN" if j == a.depth.LAYERS else f"Block {j}"


def layers(doc):
    out = []
    for j in a.SITES:
        val, held = doc["validation"][j], doc["held"][j]
        out.append(row(site(j), val[0][0], val[1][0], *held[0], *held[1], *held[2]))
    return out


def actions(doc):
    return [
        row(m, k, *v)
        for m in a.METHODS
        for k, v in zip(("Initial", "Reordered"), doc["results"][m], strict=True)
    ]


def report():
    cuts = [c for c in a.CUTS if a.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "At each residual output and the final gated features, fit separate rows to detect a requested card, matching month and unrelated digit. The first two columns count independent signs on 128 validation histories with different requested subjects and topics from the 768 used for selection. Choose the card and date sites separately on the 515 MB student. Freeze the sites across sizes. Each final fit uses all 1,536 training histories at its own size. All 2,304 instrumented final vectors reproduced the earlier measurements exactly.",
        "",
        "The other columns cover 384 different questions under two record orders, for 768 observations per factor. Right counts individual signs. Move counts shifts toward the new sign on 384 pairs. Both requires correct signs at both endpoints. The month comparison also covers cards for another subject where that comparison should have no effect on the action. The digit is an intentionally irrelevant control.",
        "",
    ]
    for c in cuts:
        doc = a.checked(c)
        card, date = doc["sites"]
        out.extend(
            [
                f"**{c}**. The selected card row reads {site(card)} and the date row reads {site(date)}. The two rows and intercepts occupy {a.path(c, a.LABEL).stat().st_size:,} bytes in the diagnostic file.",
                "",
                *table(
                    "Site/Card validation/Date validation/Card right/Move/Both/Date right/Move/Both/Digit right/Move/Both",
                    layers(doc),
                    1,
                ),
                "Apply the two signed rows in sequence to each prompt. Labels uses exact signs. Teacher weights the signs by signed changes in teacher log odds. Rotated moves the changes one group of eight. Both use the training interventions. Report correctly chosen action types by role out of 192 catalog, 96 date and 96 verdict cases per order. Change and Stable count pairs correct on both sides out of 288 each. Groups require all eight correct out of 48 groups. The last columns show the total right when negating one row and its intercept. This test chooses no verdict sign, writes no arguments and executes no searches.",
                "",
                *table(
                    "Fit/Order/Catalog/Date/Verdict/Right/Change/Stable/Groups/Flip card/Flip date",
                    actions(doc),
                    2,
                ),
            ]
        )
    return out
