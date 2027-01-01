"""Localize losses on complete search trajectories without using any search keys for fitting."""

from collections import Counter

import dense_scale_serving as service
from dense_channel_report import table
from followups import row

STAGES = ("source", "argument", "second", "extra", "invalid", "answer", "success")


def failure(opening, needed, actions, won):
    if not needed or len(needed) > 2 or not actions:
        raise ValueError("Invalid history")
    z = [tuple(x[:2]) for x in actions]
    if opening != needed[0][0]:
        result = "source"
    elif z[0] != needed[0]:
        result = "argument"
    elif len(needed) == 2 and z[1:2] != needed[1:2]:
        result = "second"
    elif len(z) <= len(needed):
        raise ValueError("No terminal action")
    elif z[len(needed)][0] in ("facts", "web"):
        result = "extra"
    elif z[len(needed)][0] in ("cutoff", "invalid"):
        result = "invalid"
    elif z[len(needed)][0] == "answer":
        result = "success" if won else "answer"
    else:
        raise ValueError("Unknown outcome")
    if won != (result == "success"):
        raise ValueError("Search success mismatch")
    return result


def stages(seq, results, teacher, wins):
    outcomes = {}
    tokens = iter(seq)
    labels = {v: k for k, v in service.source.SOURCE.items()}
    for title, (label, bench) in zip(
        ("Search A", "Search B"), service.PANELS, strict=True
    ):
        for q, record in zip(bench.panel(), results[label]["rows"], strict=True):
            if q["need"] == "read":
                continue
            if q["uid"] != record["uid"]:
                raise ValueError("Changed item order")
            key = title, (q["name"], q["condition"], q["above"])
            first = labels.get(next(tokens)[1])
            if key not in teacher:
                continue
            needed = [(k, service.g.e.keys(q)[k]) for k in service.g.e.NEEDS[q["need"]]]
            outcomes[key] = failure(first, needed, record["actions"], key in wins)
    if (
        next(tokens, None) is not None
        or set(outcomes) != teacher
        or len(outcomes) != 188
    ):
        raise ValueError("Mismatched teacher searches")
    return outcomes


def report(outcomes, base):
    rows = []
    for name, record in outcomes.items():
        lost = Counter(
            v
            for k, v in record.items()
            if outcomes[base][k] == "success" and v != "success"
        )
        totals = Counter(record.values())
        rows.append(
            row(
                name,
                188 - totals["source"],
                188 - totals["source"] - totals["argument"],
                sum(totals[k] for k in STAGES[3:]),
                totals["success"],
                *(lost[k] for k in STAGES[:-1]),
            )
        )
    return [
        "First failure on a previously successful search. Opening, Request, Sequence and Solved count cumulative progress on the teacher's 188 successes. Request includes the argument. Sequence requires all necessary requests in order. The remaining columns divide losses relative to Original into mutually exclusive groups. Second includes a missing or incorrect second request. Extra is a needless call after the required sequence. Invalid includes timeouts. Answer is a parsed but incorrect final decision or supporting detail.",
        "",
        *table(
            "Edit/Opening/Request/Sequence/Solved/Source/Argument/Second/Extra/Invalid/Answer",
            rows,
            1,
        ),
    ]
