"""Summarize position exchanges, matched to independent response trajectories."""

from collections import defaultdict
from statistics import median

import dense_three_stop as s
from dense_channel_report import table
from followups import row

REGIONS = (
    "unchanged",
    "earlier",
    "last",
    "prompt",
    "answer",
    "earlier + answer",
    "last + answer",
    "all",
)
TITLE = "**Which part of a question disrupts stopping?**"


def summarize(panel, records, actual):
    if len(records) != 2 * len(actual) or any(len(v) != 8 for v in records):
        raise ValueError("Expected eight exchanges for each label")
    rows = []
    for j, name in enumerate(REGIONS):
        stop = [r[j][1] == s.EOS for r in records]
        baseline = [r[0][1] == s.EOS for r in records]
        full = [r[-1][1] == s.EOS for r in records]
        delta = [r[j][0] - r[0][0] for r in records]
        aligned = [
            (stop[2 * i + k], end) for i, (k, end) in enumerate(actual) if k is not None
        ]
        rows.append(
            row(
                panel,
                name,
                sum(stop[::2]),
                sum(stop[1::2]),
                sum(x and not y for x, y in zip(baseline, stop, strict=True)),
                sum(not x and y for x, y in zip(baseline, stop, strict=True)),
                sum(x != y for x, y in zip(stop, full, strict=True)),
                f"{median(delta):.3f}",
                len(aligned),
                sum(a != b for a, b in aligned),
            )
        )
    return rows


def report():
    if not s.READY.exists():
        return []
    data = s.check(s.TEST)
    openings = s.opening.checked(s.w.THREE)
    trials = defaultdict(list)
    for i, (arm, record) in enumerate(zip(s.cases(s.TEST), data, strict=True)):
        if arm[1] != arm[-2]:
            raise ValueError("Supplied answer mismatch")
        trials[i // 2].append(record)
    grouped = defaultdict(list)
    actual = defaultdict(list)
    targets = [v for v in s.b.inputs() if v[0] != "train"]
    for label in openings:
        indices = s.b.select(s.opening.draw(label))
        todo = [(i, v[-1]) for i, v in enumerate(targets) if v[0] == label]
        for ix, (i, seq) in zip(indices, todo, strict=True):
            _, first, end, ok = openings[label][ix]
            for k in (0, 1):
                if s.cases(s.TEST)[i * 2 + k][3:-1] != [*seq[3:-1], seq[k]]:
                    raise ValueError("Unmatched answer suffix")
            if ok != (first in seq[:2]):
                raise ValueError("Unmatched code")
            actual[label].append((seq[:2].index(first) if ok else None, end))
            grouped[label].extend(trials[i])
    if (
        any(len(v) != 192 for v in grouped.values())
        or sum(map(len, grouped.values())) != 384
    ):
        raise ValueError("Missing continuations")
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#which-part-of-a-question-disrupts-stopping). Supply both permitted answers separately on 96 selected prompts. Each row counts cases where stop wins over the entire vocabulary after exchanging the named regions. Right and Wrong refer to which answer was supplied. Lost and gained compare with the unedited layout. Different compares stop decisions with the full exchange. Margin is the median change in stop score minus best alternative relative to the unedited layout.",
        "",
        "Live counts independent Three replies that began with a permitted token. Disagree compares stopping after that actual token with the indicated exchange. Only the all row uses the whole Three state. This replay uses one prompt at a time and includes the supplied answer in the prefix.",
        "",
        *table(
            "Draw/Region/Right/Wrong/Lost/Gained/Different/Margin/Live/Disagree",
            [r for k, v in grouped.items() for r in summarize(k, v, actual[k])],
            2,
        ),
    ]
