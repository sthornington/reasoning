"""Quantify sensitivity to requested and irrelevant digits within one history."""

from collections import defaultdict
from statistics import mean

import dense_three_digit_path as p
from dense_channel_report import table
from followups import row

TITLE = "**Which removed block makes card digits follow the evidence?**"
ATTENTION = tuple(f"a{k}" for k in p.LINKS)


def milestones():
    yield p.marker(p.RESET)


def contrast(labels, outputs):
    if len(set(labels)) != 2 or len(outputs) != 4:
        raise ValueError("Expected two independent binary changes")
    u, v = (t - p.DIGIT for t in labels)
    if not (0 <= u < 10 and 0 <= v < 10):
        raise ValueError("Wrong digit pair")
    gaps, exact, number, stopped = [], 0, 0, 0
    for i, (winner, _, *digits) in enumerate(outputs):
        truth = labels[i // 2]
        gaps.append(digits[u] - digits[v])
        exact += winner == truth
        number += p.DIGIT + max(range(10), key=digits.__getitem__) == truth
        stopped += winner == 2
    a, b, c, d = gaps
    source = (a + b - c - d) / 2
    distraction = (a + c - b - d) / 2
    return (
        source,
        distraction,
        source - distraction,
        int(number == 4),
        int(exact == 4),
        exact,
        stopped,
    )


def score(examples, outputs, modes):
    if len(outputs) != 4 * len(modes) * len(examples):
        raise ValueError("Missing intervention")
    totals = {}
    for i, arm in enumerate(modes):
        selected = outputs[i :: len(modes)]
        by_name = defaultdict(list)
        stats = []
        for n, (subject, _, _, labels, *_) in enumerate(examples):
            r = contrast(labels, selected[4 * n : 4 * n + 4])
            stats.append(r)
            by_name[subject].append(r[2])
        groups = {k: mean(v) for k, v in by_name.items()}
        if len(set(map(len, by_name.values()))) != 1:
            raise ValueError("Unequal subject counts")
        col = list(zip(*stats, strict=True))
        totals[arm] = (
            [*(mean(a) for a in col[:3]), *(sum(a) for a in col[3:])],
            groups,
        )
    return totals


def panel(stage):
    if stage not in (p.TRAIN, p.OTHER):
        raise ValueError("Expected crossed inputs")
    cases = [entry for entry in p.panel() if (entry[0] < 12) == (stage == p.TRAIN)]
    return score(cases, p.checked(stage), p.MODES)


def compare(data, a, b):
    groups = data[a][1]
    baseline = data[b][1]
    if set(groups) != set(baseline):
        raise ValueError("Changed subjects")
    changes = [groups[k] - baseline[k] for k in groups]
    return [mean(changes), sum(x > 0 for x in changes), sum(x < 0 for x in changes)]


def leader(data):
    return max(ATTENTION, key=lambda arm: data[arm][0][2])


def report():
    if not p.marker(p.RESET).is_file():
        return []
    p.checked(p.RESET)
    a, b = panel(p.TRAIN), panel(p.OTHER)
    best = leader(a)
    rows, changes = [], []
    for label, data in [("Discovery", a), ("Other", b)]:
        for arm, (values, _) in data.items():
            rows.append(row(label, arm, *(f"{x:.3f}" for x in values[:3]), *values[3:]))
        for first, second in [
            (best, "cut"),
            ("full", "cut"),
            ("attention", "ffn"),
            *(("full", f"minus{k}") for k in p.LINKS),
        ]:
            diff, up, down = compare(data, first, second)
            changes.append(row(label, first, second, f"{diff:.3f}", up, down))
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#which-removed-block-makes-card-digits-follow-the-evidence). The model received the correct command prefix. The terminal feed-forward features for both endpoints matched the physical cuts exactly on 216 unmodified prefixes. Repeating those endpoints after the interventions reproduced the same outputs.",
        "",
        "Cut suppresses the three additional blocks. Full restores them. Attention and FFN restore just that type of update across all three. A lowercase a restores one attention path, b one whole block and minus removes one block from Full. All other weights, including the stopping correction, stayed fixed.",
        "",
        "Source and Other card measure changes in the two-digit score difference. Net subtracts the second from the first. Ten and All require four correct predictions among ten digits and the entire vocabulary respectively, out of 144 sets on discovery and 72 on other subjects. Correct and Stopped count individual prompts among 576 and 288.",
        "",
        *table("Panel/Path/Source/Other card/Net/Ten/All/Correct/Stopped", rows, 2),
        f"The leading single attention path on discovery was {best}. Changes compare Net against a reference. Ahead and Behind count subjects among twelve per panel.",
        "",
        *table("Panel/Path/Reference/Change/Ahead/Behind", changes, 3),
    ]
