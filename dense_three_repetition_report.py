"""Compare termination and useful copying under a factorial rank intervention."""

import dense_three_card_report as card
import dense_three_repetition as x
from dense_channel_report import table
from followups import row

TITLE = "**Which tool correction keeps the smaller model repeating?**"


def milestones():
    yield x.marker(x.RESET)


def rate(items, targets):
    return sum(
        list(tokens) == target
        for (tokens, _), target in zip(items, targets, strict=True)
    )


def copied(items, targets):
    return {
        i
        for i, ((tokens, _), target) in enumerate(zip(items, targets, strict=True))
        if list(tokens[:3]) == target[:3]
    }


def report():
    if not x.marker(x.RESET).is_file():
        return []
    x.verified(verify=True)
    x.checked(x.RESET)
    conditions = []
    sizes = []
    original = [q["ids"] for q in x.prior.commands()]
    targets = [text[2:] for _, _, text in x.card.cases()]
    for arm in x.ORDER[:-1]:
        items, sec, rss = x.checked(arm)
        a, b = items[48:144], items[144:]
        hits = copied(a, targets)
        also = copied(b, targets)
        conditions.append(
            row(
                arm,
                rate(items[:48], original),
                len(hits),
                len(also),
                len(hits & also),
                rate(a, targets),
                rate(b, targets),
            )
        )
        sizes.append(
            row(
                arm,
                *card.unfinished(items),
                *(card.unfinished(group)[1] for group in (items[:48], a, b)),
                f"{sec:.2f}",
                f"{rss:.1f}",
            )
        )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#which-tool-correction-keeps-the-smaller-model-repeating). Stack combines word, action, continuation and stopping corrections. Neither removes both verdict and continuation. NoSource removes the two source directions as a control. The first 144 responses reproduced the earlier replies and restoring Stack reproduced all 240.",
        "",
        "Exact requires a whole independent command on 48 histories. Last and First count correct three-digit numbers among 96 histories with the verdict and space supplied. Both counts successes in both orders. Suffix requires the entire remaining sequence.",
        "",
        *table("Model/Exact/Last/First/Both/Suffix last/Suffix first", conditions, 1),
        "Limits count running out of 24 tokens. Repeat and Final NO count limited replies ending in a tripled span or the NO token. Three columns split the limits by task. Tokens exclude repeat requests. Time and peak resident memory in MiB include them.",
        "",
        *table(
            "Model/Tokens/Limits/Repeat/Final NO/Independent/Last/First/Seconds/RSS",
            sizes,
            1,
        ),
    ]
