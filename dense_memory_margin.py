"""Separate the magnitude of a comparison response from the verdict it emits."""

from statistics import median

import dense_memory_pair as trial
from followups import row

YES, NO = trial.cases.n.YES, trial.cases.n.NO
START = "**Did the transplanted difference reverse the verdict?**"


def offsets(orders):
    return {
        k: median(score for batch in orders for _, score in batch[k])
        for k in trial.RULES
    }


def summarize(x, y, gold, cut):
    if (
        len(x) != len(y)
        or len(y) != len(gold)
        or not gold
        or len(gold) % 2
        or set(gold) != {YES, NO}
    ):
        raise ValueError("Unexpected matched quantities")
    changes = []
    openings = []
    before = [set(), set()]
    after = [set(), set()]
    for i in range(0, len(gold), 2):
        conflict = int(gold[i] != gold[i + 1])
        if conflict:
            direction = 1 if gold[i] == YES else -1
            changes.append(min((m[i][1] - m[i + 1][1]) * direction for m in (x, y)))
        for j in (i, i + 1):
            openings.append(all(m[j][0] in (YES, NO) for m in (x, y)))
        for threshold, groups in [(0.0, before), (cut, after)]:
            if all(
                (m[j][1] - threshold) * (1 if gold[j] == YES else -1) > 0
                for m in (x, y)
                for j in (i, i + 1)
            ):
                groups[conflict].add(i // 2)
    if not changes:
        raise ValueError("No conflicts")
    return {
        "emitted": sum(openings),
        "direction": sum(q > 0 for q in changes),
        "median": median(changes),
        "low": min(changes),
        "original": len(before[1]),
        "equal": len(before[0]),
        "shifted": len(after[1]),
        "updated": len(after[0]),
        "lost": len(before[0] - after[0]),
    }


def qualifies(results):
    v = results["values"]
    return (
        v["shifted"] > max(48, v["original"])
        and v["lost"] == 0
        and all(
            v["shifted"] > results[k]["shifted"]
            for k in ("standard", "keys", "reverse", "wrong")
        )
    )


def report():
    if not trial.marker("first").exists():
        return []
    initial = trial.checked("first")
    cuts = offsets(initial)
    gold = [v for _, v in trial.cases.checked()]
    rows = []
    for label in ("first", "last"):
        if not trial.marker(label).exists():
            continue
        a, b = initial if label == "first" else trial.checked(label)
        answers = [gold[j] for i in trial.selected(label) for j in (i, i + 1)]
        if (
            len(answers) != 384
            or sum(x != y for x, y in zip(answers[::2], answers[1::2], strict=True))
            != 96
        ):
            raise ValueError("Incorrect pair distribution")
        results = {k: summarize(a[k], b[k], answers, cuts[k]) for k in trial.RULES}
        for k, v in results.items():
            state = (
                ("yes" if qualifies(results) else "no")
                if k == "values" and label == "last"
                else "—"
            )
            rows.append(
                row(
                    label,
                    k,
                    v["emitted"],
                    v["direction"],
                    f"{v['median']:.4f}",
                    f"{v['low']:.4f}",
                    v["original"],
                    v["equal"],
                    f"{cuts[k]:.4f}",
                    v["shifted"],
                    v["updated"],
                    v["lost"],
                    state,
                )
            )
    return [
        START
        + " [Test how far the scores move](ACTIVATIONS.md#is-the-transferred-signal-strong-enough-to-reverse-a-verdict). Open counts replies starting with either verdict in both batch orders, regardless of correctness. For each conflict pair take the smaller of the two signed changes in YES minus NO, oriented toward the correct switch. Direction counts positive changes. Median and Minimum measure those changes in logits. Conflict and Equal require both correct signs in both orders at a threshold of zero. The offset is a separate median estimated from all first-panel margins for each method. Shifted columns use that frozen threshold, with losses among equal pairs. Only Values on the last panel is the prospective offset test.",
        "",
        "| Panel | Change | Open /384 | Direction /96 | Median | Minimum | Conflict /96 | Equal /96 | Offset | Shifted conflict | Shifted equal | Equal lost | Pass |",
        "|---|---|" + "---:|" * 10 + "---|",
        *rows,
        "",
    ]
