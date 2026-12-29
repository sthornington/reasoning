"""Do paired rule reversals survive deliberation? Track exact teacher successes."""

import rule_stage as stage
from followups import row

OUTCOMES = ("right", "one", "three", "neutral", "reversed", "changed", "invalid")


def classify(entries, questions):
    """Classify errors under opposite rules, keeping malformed replies in the count."""
    if len(entries) != len(questions) or len(entries) % 2:
        raise ValueError("Missing instruction")
    states = []
    for i in range(0, len(entries), 2):
        q, other = questions[i : i + 2]
        if (
            q.uid[:-1] != other.uid[:-1]
            or not q.uid.endswith("-0")
            or not other.uid.endswith("-1")
        ):
            raise ValueError("Unpaired instructions")
        names = {n.casefold() for n in stage.s.f.names.roles(q.prompt)}
        if (
            names != {n.casefold() for n in stage.s.f.names.roles(other.prompt)}
            or len(names) != 4
        ):
            raise ValueError("Different candidate names")
        targets = (q.answer.casefold(), other.answer.casefold())
        if targets[0] == targets[1] or not set(targets) <= names:
            raise ValueError("Invalid rule reversal")
        guesses = []
        for problem, v in zip((q, other), entries[i : i + 2], strict=True):
            word = v["pred"].strip().casefold() if v["done"] else ""
            if v["uid"] != problem.uid or v["correct"] != (
                word == problem.answer.casefold()
            ):
                raise ValueError("Reply alignment or scoring changed")
            guesses.append(word)
        states.append(outcome(*guesses, targets, names))
    return states


def outcome(a, b, targets, names):
    if a not in names or b not in names:
        return "invalid"
    if a == b:
        return "one" if a == targets[0] else "three" if a == targets[1] else "neutral"
    if (a, b) == targets:
        return "right"
    return "reversed" if (b, a) == targets else "changed"


def summary(ref, old, new):
    if not len(ref) == len(old) == len(new) or (set(ref) | set(old) | set(new)) - set(
        OUTCOMES
    ):
        raise ValueError("Incomplete or invalid paired results")
    selected = [(u, v) for t, u, v in zip(ref, old, new, strict=True) if t == "right"]
    before = [u for u, v in selected]
    after = [v for u, v in selected]
    shared = sum(u == v == "right" for u, v in selected)
    counts = [[states.count(k) for k in OUTCOMES] for states in (before, after)]
    return (
        len(selected),
        counts,
        [shared, before.count("right") - shared, after.count("right") - shared],
    )


def lost_pairs(ref, old, new):
    losses = [
        v
        for t, u, v in zip(ref, old, new, strict=True)
        if t == u == "right" and v != "right"
    ]
    return [losses.count(k) for k in OUTCOMES[1:]]


def report():
    rows, paired, failures = [], [], []
    for panel, bench in stage.PANELS.items():
        if not bench.marker("teacher", stage.s.LONG).exists():
            continue

        def read(k, budget, bench=bench):
            data, _ = bench.checked(k, budget)
            return classify(data["rows"], bench.questions())

        teacher = read("teacher", stage.s.LONG)
        for k in stage.FILES:
            limits = (stage.s.SHORT, stage.s.LONG)
            if not all(bench.marker(k, b).exists() for b in limits):
                continue
            old, new = (read(k, b) for b in limits)
            n, counts, changes = summary(teacher, old, new)
            losses = lost_pairs(teacher, old, new)
            if sum(losses) != changes[1]:
                raise ValueError("Missing longer-budget loss")
            ids = stage.LABELS[panel], stage.NAMES[k]
            for b, values in zip(limits, counts, strict=True):
                rows.append(row(*ids, b, n, *values))
            paired.append(row(*ids, n, *changes))
            failures.append(row(*ids, changes[1], *losses))
    if not rows:
        return []
    return [
        "### Does deliberation recover the rule switch on the same problems?",
        "",
        "Restrict each panel to pairs the 120B teacher solved at 768 tokens. Only the requested number of true statements changes between the two questions. One, Three and Neutral count giving the same name twice, classified by which rule it satisfies. Reversed means both correct names in the wrong order. Changed covers all remaining distinct valid answers. Invalid includes an unfinished answer or a reply outside the four names. Every eligible pair enters exactly one category.",
        "",
        "| Panel | File | Tokens | Teacher pairs | Right | One | Three | Neutral | Reversed | Changed | Invalid |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Each student uses the same file in both rows. The comparison changes both the token limit and whether the model can deliberate. The following counts follow individual teacher successes. Related pairs share twelve underlying problems per panel.",
        "",
        "| Panel | File | Teacher pairs | Both budgets | Only 24 | Only 768 |",
        "|---|---|---:|---:|---:|---:|",
        *paired,
        "",
        "For the pairs solved only at 24 tokens, how did the answer fail at 768? The categories use the same definitions as above.",
        "",
        "| Panel | File | Lost | One | Three | Neutral | Reversed | Changed | Invalid |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *failures,
        "",
    ]
