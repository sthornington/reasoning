"""Test one-unit changes on the paired unassisted calculation responses."""

import re
from collections import Counter

import digit_unaided as trial
from followups import row
from width_study import read

teacher, v = trial.teacher, trial.v
KINDS = ("exact", "format", "shift", "reverse", "same", "other", "missing")


def integer(text):
    # Keep the answer format check separate from its numeric value.
    t = text.strip()
    return int(t) if re.fullmatch(r"[+-]?[0-9]{1,768}", t) else None


def check_pair(pair, op):
    left, right = pair
    parsed = []
    for question, work, answer in pair:
        m = re.fullmatch(r"(.+?=(-?[0-9]+)\. )(-?[0-9]+)([+-])([0-9]+)", work)
        if m is None:
            raise ValueError("Missing final operation")
        prefix, before, subtotal, sign, n = m.groups()
        numbers = list(re.finditer(r"[0-9]+", question))
        if not numbers:
            raise ValueError("No operand")
        last = numbers[-1]
        shell = (question[: last.start()], question[last.end() :])
        if (
            before != subtotal
            or sign != op
            or n != last.group()
            or int(subtotal) + int(sign + n) != int(answer)
        ):
            raise ValueError("Incorrect final operand")
        parsed.append((shell, prefix, int(sign + n)))
    if (
        parsed[0][:2] != parsed[1][:2]
        or parsed[1][2] - parsed[0][2] != 1
        or int(right[2]) - int(left[2]) != 1
    ):
        raise ValueError("Unmatched pair")


def classify(pred, gold):
    a, b = (integer(t) for t in pred)
    if a is None or b is None:
        return "missing"
    if b - a == 1:
        if tuple(pred) == tuple(gold):
            return "exact"
        return "format" if a == int(gold[0]) else "shift"
    return {-1: "reverse", 0: "same"}.get(b - a, "other")


def expected(inputs):
    """Mean number of +1 responses after deranging second replies within a block."""
    if len(inputs) < 4 or len(inputs) % 2:
        raise ValueError("Not enough comparison pairs")
    left = [integer(t) for t in inputs[::2]]
    right = [integer(t) for t in inputs[1::2]]
    counts = Counter(right)
    return sum(
        counts[x + 1] - int(y == x + 1)
        for x, y in zip(left, right, strict=True)
        if x is not None
    ) / (len(left) - 1)


def summarize(questions, predictions):
    if len(questions) != 800 or len(predictions) != 800:
        raise ValueError("Expected both sets")
    results = []
    for op, offset in (("-", 0), ("+", 100)):
        counts = Counter()
        control = 0
        for begin in range(offset, 800, 200):
            control += expected(predictions[begin : begin + 100])
            for j in range(begin, begin + 100, 2):
                q = questions[j : j + 2]
                check_pair(q, op)
                counts[classify(predictions[j : j + 2], [x[2] for x in q])] += 1
        if sum(counts.values()) != 200 or not set(counts) <= set(KINDS):
            raise ValueError("Wrong totals")
        results.append((counts, control))
    return results


def sources():
    teacher.checked()

    def replies(data):
        return [r["pred"].strip() if r["done"] else "" for r in data["rows"]]

    yield "120B teacher", replies(read(teacher.DONE)["data"])
    drafts = [v.checked(replica)[1]["unaided"] for replica in (False, True)]
    yield "Original drafts", [t for table in drafts for t in table["draft"]]
    yield "Edited review", [t for table in drafts for t in table["units-real"]["texts"]]
    for k in trial.ARMS:
        if trial.marker(k).exists():
            yield trial.z.FILES[k], replies(trial.checked(k)[1])


def report():
    if not teacher.DONE.is_file():
        return []
    qs = v.d.c.prompts()[400:] + v.other.panel()[400:]
    if [(q.prompt, q.answer) for q in teacher.cases()] != [(q, y) for q, _, y in qs]:
        raise ValueError("Changed question order")
    lines = [
        "## Do unaided answers track a one-unit change?",
        "",
        "The final amount increases by one for addition and falls by one for subtraction. In both cases the answer should rise by one. Each row pools 200 pairs from the two [unaided panels](ACTIVATIONS.md#do-unaided-answers-respond-to-the-last-change). We check the numeric response even when the model missed the correct total. Only Exact earns pair credit.",
        "",
        "The columns from Exact through Missing are mutually exclusive. Format means both numbers are right with different formatting. Offset means the two numbers are wrong by the same nonzero amount. Other counts remaining numeric changes. All +1 sums Exact, Format and Offset. Unrelated is the expected count of +1 changes after pairing each first response with every unrelated second response within its task, length and set.",
        "",
        "| File | Task | Exact | Format | Offset | −1 | Same | Other | Missing | All +1 | Unrelated |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in sources():
        for title, (counts, control) in zip(
            ("Subtract", "Add"), summarize(qs, values), strict=True
        ):
            lines.append(
                row(
                    name,
                    title,
                    *(counts[k] for k in KINDS),
                    sum(counts[k] for k in KINDS[:3]),
                    f"{control:.1f}",
                )
            )
    return [*lines, ""]
