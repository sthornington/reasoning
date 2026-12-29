"""Score the proposed name under every statement in an exactly-one task."""

import re
from collections import Counter

from followups import row

STEM = re.compile(
    r"One of ([a-zA-Z, ]+) holds a key\. Exactly one of these four statements is true\. "
)
CLUE = re.compile(r"The holder is (not )?one of \[([a-zA-Z, ]+)\]\. ")
ENDING = "Who holds it? Give only the name."


def classify(prompt, gold, answer):
    head = STEM.match(prompt)
    if not head:
        raise ValueError("Different logic problem")
    options = head[1].casefold().split(", ")
    if len(set(options)) != 4 or len(options) != 4:
        raise ValueError("Missing candidates")
    counts = Counter(dict.fromkeys(options, 0))
    pos = head.end()
    for _ in range(4):
        clause = CLUE.match(prompt, pos)
        if not clause:
            raise ValueError("Unrecognized statement")
        group = clause[2].casefold().split(", ")
        if (
            len(set(group)) != len(group)
            or len(group) not in (1, 2)
            or not set(group) < set(options)
        ):
            raise ValueError("Unknown candidate")
        for name in options:
            counts[name] += int((name in group) != bool(clause[1]))
        pos = clause.end()
    if prompt[pos:] != ENDING or [k for k, v in counts.items() if v == 1] != [
        gold.casefold()
    ]:
        raise ValueError("Unverified answer or instruction")
    return counts.get(answer.strip().casefold(), "invalid")


def profile(panel, name, cases, doc):
    histogram = Counter()
    for q, item in zip(cases, doc["rows"], strict=True):
        if q.uid != item["uid"] or q.domain != item["domain"]:
            raise ValueError("Changed example order")
        if q.domain == "logic":
            count = classify(q.prompt, q.answer, item["pred"] if item["done"] else "")
            if (count == 1) != item["correct"]:
                raise ValueError("Different scoring")
            histogram[count] += 1
    if sum(histogram.values()) != 16:
        raise ValueError("Incomplete logic comparison")
    return row(panel, name, *(histogram[i] for i in range(5)), histogram["invalid"])


def table(profiles):
    if not profiles:
        return []
    return [
        "The sixteen logic questions require exactly one true statement. For each reply, we counted how many statements would be true if its proposed person held the key. Invalid includes unfinished responses and replies outside the four names. This diagnostic does not show how the model arrived at the answer.",
        "",
        "| Panel | File | Zero | One (correct) | Two | Three | Four | Invalid |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *profiles,
        "",
    ]
