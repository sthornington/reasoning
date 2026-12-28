"""Score proposed alternatives to the correct rule on paired teacher successes."""

import re
from collections import Counter

from followups import row


def votes(case):
    start, rest = case.prompt.casefold().split(" holds a key. ")
    names = start.removeprefix("one of ").split(", ")
    signs = re.findall(r"the holder is (not )?one of \[([^\]]+)\]\.", rest)
    if len(set(names)) != 4 or len(signs) != 4:
        raise ValueError("Unrecognized logic puzzle")
    counts = {
        name: sum((name in group.split(", ")) != bool(neg) for neg, group in signs)
        for name in names
    }
    if [n for n, hits in counts.items() if hits == 1] != [case.answer.casefold()]:
        raise ValueError("Puzzle has no unique valid answer")
    return counts


def tally(qs, records, teacher):
    counts = Counter()
    for case, item in zip(qs, records, strict=True):
        if case.uid != item["uid"]:
            raise ValueError("Unexpected question order")
        if case.uid.rsplit("-", 1)[0] not in teacher:
            continue
        guess = item["pred"].strip().casefold() if item["done"] else ""
        target = case.answer.casefold()
        if case.domain == "logic":
            choices = votes(case)
            top = max(choices.values())
            counts["logic"] += 1
            counts["correct"] += guess == target
            counts["name"] += guess in choices
            counts["maximum"] += choices.get(guess) == top
            size = sum(n == top for n in choices.values())
            counts["uniform"] += size / 4
            if size == 1:
                counts["unique"] += 1
                counts["unique_maximum"] += choices.get(guess) == top
        elif case.domain == "riddle":
            if (
                len(target) != 3
                or "My tail" not in case.prompt.partition("My middle")[0]
            ):
                raise ValueError("Unrecognized letter puzzle")
            if target[1] == target[2]:
                continue
            counts["distinct"] += 1
            counts["head"] += len(guess) == 3 and guess[0] == target[0]
            counts["middle"] += len(guess) == 3 and guess[1] == target[1]
            counts["tail"] += len(guess) == 3 and guess[2] == target[2]
            counts["ordered"] += guess == target
            counts["swapped"] += guess == target[0] + target[2] + target[1]
    return counts


def results(panel, name, qs, records, teacher):
    t = tally(qs, records, teacher)
    return row(
        panel,
        name,
        t["logic"],
        t["name"],
        t["correct"],
        t["maximum"],
        f"{t['uniform']:.2f}",
        t["distinct"],
        t["ordered"],
        t["swapped"],
    )


def report(rows):
    if not rows:
        return []
    return [
        "### Which wrong rules recur before compression?",
        "",
        "Each row counts individual answers from pairs the teacher solved. We identified these patterns on Main and Repeat. The [predictions for Fresh](ACTIVATIONS.md#which-wrong-rules-recur-before-compression) concern the intact student. Both variants of each puzzle contribute and can be correlated.",
        "",
        "Logic asks for exactly one true statement. Name counts answers giving a listed name. Most counts choices satisfying the largest number of statements, including ties. Uniform gives the expected Most count if each answer chose uniformly among the four names. Letter questions give clues in head, tail, middle order. Distinct excludes cases where middle and tail coincide. Clue order counts exact head, tail, middle responses. All invalid responses remain in the applicable totals.",
        "",
        "| Panel | Model | Logic | Name | Correct | Most | Uniform | Distinct | Correct letters | Clue order |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
