"""Paired answer changes from additional work on the same puzzle and its twin."""

import dense_logic_time as l
from followups import row
from width_study import read


def keys(qs):
    return [l.parse(q)[1] for q in qs]


def correct(targets, guesses):
    if len(targets) != len(guesses) or len(targets) % 2:
        raise ValueError("Unpaired results")
    singles = {
        i
        for i, (scores, g) in enumerate(zip(targets, guesses, strict=True))
        if g >= 0 and scores[g] == 1
    }
    pairs = {j // 2 for j in range(0, len(guesses), 2) if {j, j + 1} <= singles}
    return singles, pairs


def summary(targets, guesses):
    singles, pairs = correct(targets, guesses)
    maximum = sum(
        g >= 0 and counts[g] == max(counts)
        for counts, g in zip(targets, guesses, strict=True)
    )
    chance = sum(c.count(max(c)) / len(c) for c in targets)
    opposite = sum(g >= 0 and targets[i ^ 1][g] == 1 for i, g in enumerate(guesses))
    same = sum(
        x == y and x >= 0 for x, y in zip(guesses[::2], guesses[1::2], strict=True)
    )
    return [
        len(singles),
        len(pairs),
        opposite,
        maximum,
        f"{chance:.2f}",
        guesses.count(-1),
        same,
    ]


def turns(targets, before, after):
    a, b = correct(targets, before)
    x, y = correct(targets, after)
    return (
        len(a & x),
        len(x - a),
        len(a - x),
        len(b & y),
        len(y - b),
        len(b - y),
        sum(p == q and p >= 0 for p, q in zip(before, after, strict=True)),
    )


def report():
    rows, changes, lengths = [], [], []
    for k in l.t.a.LAYOUTS:
        if not l.marker(k).exists():
            continue
        qs, data = l.checked(k)
        doc = read(l.ordinary(k))
        saved = {r["uid"]: r for r in doc["rows"]}
        original = [l.choice(q, saved[q.uid]["pred"]) for q in qs]
        predictions = {
            arm: [p for p, _, _ in records]
            for arm, records in data["answers"].items()
            if arm != "replay"
        }
        all_targets = keys(qs)
        if (
            len(correct(all_targets, original)[1])
            != read(l.marker(k))["config"]["baseline"]
        ):
            raise ValueError("Reference mismatch")
        for draw in (1, 2):
            span = slice((draw - 1) * 16, draw * 16)
            targets = all_targets[span]
            outputs = {
                "original": original[span],
                **{arm: values[span] for arm, values in predictions.items()},
            }
            for arm, guesses in outputs.items():
                rows.append(row(k, draw, arm, *summary(targets, guesses)))
            contrasts = [
                ("original", "741-own"),
                ("empty", "1509-own"),
                ("165-own", "741-own"),
                ("741-own", "1509-own"),
            ]
            for cap in l.CAPS:
                contrasts.append((f"{cap}-other", f"{cap}-own"))
                states = data["work"][span]
                closed = sum(n < cap and s == "closed" for n, s in states)
                early = sum(n < cap and s == "early" for n, s in states)
                used = sum(min(n, cap) for n, _ in states)
                lengths.append(
                    row(
                        k,
                        draw,
                        cap,
                        cap + len(l.END) + l.LIMIT,
                        closed,
                        early,
                        len(states) - closed - early,
                        f"{used / len(states):.1f}",
                    )
                )
            for left, right in contrasts:
                changes.append(
                    row(
                        k,
                        draw,
                        left,
                        right,
                        *turns(targets, outputs[left], outputs[right]),
                    )
                )
    if not rows:
        return []
    return [
        "### Does more time recover the logic pairs?",
        "",
        "Each draw contains eight pairs. A single negation changes which person makes exactly one of four statements true. The 120B teacher solved all eight pairs on both draws at 768 tokens. These are reused development problems. The [timing experiment](ACTIVATIONS.md#does-more-time-correct-the-logic-decision) uses the selective layer 13 student on each layout.",
        "",
        "Original is the earlier autonomous run. The other conditions read out one fresh greedy trajectory at different times. Empty requests an immediate answer. Own uses at most the indicated number of work tokens. Other supplies only the work from the paired question as a diagnostic. The question stays fixed. We allow three tokens to close work and 24 for the answer. The longest run gives the student twice the teacher's budget. No answer key enters the generation.",
        "",
        "Opposite counts choices of the other question's correct name. Maximum counts choices making as many statements true as possible. Guess is the expected maximum count under uniform random choice among the four names, including ties. Invalid includes missing answers. Same counts pairs with one valid name repeated. These counts overlap.",
        "",
        "| Layout | Draw | Work | Answers /16 | Pairs /8 | Opposite /16 | Maximum /16 | Guess | Invalid /16 | Same /8 |",
        "|---|---:|---|" + "---:|" * 7,
        *rows,
        "",
        "For each change, Kept, Gained and Lost count correct individual answers or correct pairs. Unchanged counts the same valid answer on both runs, whether right or wrong. The first comparison checks agreement with the original 768-token deployment. Batching and the closing sequence can differ. Repeating the middle readout after the interventions required identical predictions, answer lengths and completion flags.",
        "",
        "| Layout | Draw | From | To | Answers kept | Gained | Lost | Pairs kept | Gained | Lost | Unchanged /16 |",
        "|---|---:|---|---|" + "---:|" * 7,
        *changes,
        "",
        "Closed means that the model ended work voluntarily by this point. Early means it terminated before closing the work field. At limit means the readout interrupted work. Mean work excludes the boundary and final answer. Earlier readouts never feed back into the ongoing computation.",
        "",
        "| Layout | Draw | Work cap | Total allowance | Closed /16 | Early /16 | At limit /16 | Mean work |",
        "|---|" + "---:|" * 7,
        *lengths,
        "",
    ]
