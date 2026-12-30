"""Disjoint answer outcomes on teacher wins plus an overlapping stopping diagnostic."""

from collections import Counter

from followups import row

CATEGORIES = ("correct", "repeated", "reversed", "outside", "missing", "changed")


def summarize(gold, rows, questions):
    """A pair must have two distinguishable targets and the same replies in both runs."""
    choices = {}
    counts = Counter()
    for q in questions:
        key = q.uid.rsplit("-", 1)[0]
        if key in gold:
            choices.setdefault(key, []).append(q)
    if set(choices) != gold:
        raise ValueError("Missing teacher pair")
    for pair in choices.values():
        if len(pair) != 2:
            raise ValueError("Wrong pair size")
        right = [q.answer.strip().casefold() for q in pair]
        if len(set(right)) != 2 or not all(right):
            raise ValueError("Indistinguishable targets")
        answers = []
        forced = False
        for records in rows:
            response = []
            for q in pair:
                entry, (_, state) = records[q.uid]
                if state not in ("early", "limit", "closed"):
                    raise ValueError("Unknown boundary")
                forced |= state != "closed"
                response.append((entry["done"], entry["pred"].strip().casefold()))
            answers.append(response)
        initial, other = answers
        actual = [x for _, x in initial]
        if initial != other:
            category = "changed"
        elif not all(done and text for done, text in initial):
            category = "missing"
        elif actual == right:
            category = "correct"
        elif not set(actual) <= set(right):
            category = "outside"
        elif actual[0] == actual[1]:
            category = "repeated"
        else:
            category = "reversed"
        counts[category] += 1
        counts["forced"] += int(forced)
    result = [counts[name] for name in CATEGORIES]
    if sum(result) != len(gold):
        raise ValueError("Unclassified outcome")
    return [len(gold), *result, counts["forced"]]


def entries(label, gold, runs, questions, orders):
    a, b = (runs[m] for m in orders)
    lines = []
    for key in ("unaided", "logic", "riddle", "evidence"):
        values = summarize(gold[key], (a[1], b[1]), questions)
        if values[1] != len(gold[key] & a[0][key] & b[0][key]):
            raise ValueError("Different stable correct answers")
        lines.append(row(label, key, *values))
    return lines


def table(lines):
    if not lines:
        return []
    return [
        "Among teacher successes, count each pair once. Changed means at least one normalized answer or completion status differed between orders. Among the rest, Missing means at least one unfinished or empty answer. Outside means a completed answer differed from both reference answers. Repeated and Reversed use only the two reference answers. Forced overlaps these categories and counts pairs for which at least one answer required the controller to close the work field in either order. The stopping state is observed after generation. It cannot establish what would happen under a different controller. Logic and riddle are subsets of unaided.",
        "",
        "| File | Skill | Teacher | Correct | Repeated | Reversed | Outside | Missing | Changed | Forced |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def logic(label, gold, runs, questions, orders):
    import dense_logic_time as puzzle

    chosen = right = invalid = unstable = highest = 0
    uniform = 0.0
    for q in questions:
        if q.uid.rsplit("-", 1)[0] not in gold["logic"]:
            continue
        _, counts, _ = puzzle.parse(q)
        left, other = (runs[m][1][q.uid][0] for m in orders)

        def answer(r):
            return r["done"], r["pred"].strip().casefold()

        if answer(left) != answer(other):
            unstable += 1
            continue
        idx = puzzle.choice(q, left["pred"]) if left["done"] else -1
        if idx < 0:
            invalid += 1
            continue
        if counts[idx] == 1:
            right += 1
            continue
        chosen += 1
        highest += int(counts[idx] == max(counts))
        uniform += sum(x != 1 and x == max(counts) for x in counts) / 3
    size = 2 * len(gold["logic"])
    if chosen + right + invalid + unstable != size:
        raise ValueError("Unaccounted logic choices")
    return row(label, size, right, chosen, highest, f"{uniform:.2f}", invalid, unstable)


def logic_table(rows):
    if not rows:
        return []
    return [
        "As an exploratory check, enumerate the four people's truth counts on each individual question from a teacher-solved logic pair. The answer must make exactly one clue true. Highest counts wrong legal names that maximize the number true, including ties. Uniform is the expected count if an incorrect legal name were drawn uniformly from the three wrong names on each of those same questions. The other columns distinguish missing or unrecognized answers from changes between orders. This describes choices and cannot establish the rule used internally.",
        "",
        "| File | Questions | Correct | Wrong legal | Highest | Uniform | Unrecognized | Changed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
