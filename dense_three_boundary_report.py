"""Report the effect of active regions and partial writes on first action logits."""

from collections import defaultdict
from statistics import median

import dense_three_boundary as d
from dense_channel_report import table
from followups import row

TITLE = "**Where does the four-channel write disturb generation?**"


def count(records, cell):
    pref = legal = right = 0
    groups = defaultdict(list)
    for key, pair, scores in records:
        margin, win = scores[cell]
        pref += int(margin > 0)
        legal += int(win in pair)
        right += int(win == pair[0])
        groups[key].append(win == pair[0])
    if any(len(v) != 4 for v in groups.values()):
        raise ValueError("Incomplete reversals")
    return pref, legal, right, sum(all(v) for v in groups.values())


def report():
    if not d.READY.exists():
        return []
    regions = defaultdict(list)
    panels = defaultdict(list)
    for (label, group, code, _, _, seq), (ratios, scores) in zip(
        d.inputs(), d.checked(), strict=True
    ):
        regions[label].append(ratios)
        panels[label].append(((group, code), seq[:2], scores))
    items = []
    energy = []
    for label, cases in panels.items():
        earlier, last = zip(*regions[label], strict=True)
        energy.append(
            row(label, len(cases), *(f"{median(x):.5f}" for x in (earlier, last)))
        )
        for i, (scope, gain) in enumerate(d.CELLS):
            items.append(row(label, scope, gain, *count(cases, i)))
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#where-does-the-four-channel-write-disturb-generation). Pad and Three share the same prefix states up to the layer 13 feed-forward block. Each value is the median ratio of the change in residual norm to the baseline norm in the named region, calculated as the norm of the difference divided by the norm of the original state.",
        "",
        *table("Panel/Prompts/Earlier/Last", energy, 1),
        "Replace Pad with Three on only the indicated positions at layer 13. Scale multiplies the activation difference. Preferred compares only the two possible labels. Legal and Right require an unrestricted winning token. Four requires all four first tokens to be right for the same underlying problem and response code. Full exchanges and original scores repeated exactly. No answer sequence is generated here.",
        "",
        *table("Panel/Region/Scale/Preferred/Legal/Right/Four", items, 2),
    ]
