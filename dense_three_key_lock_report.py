"""Distinguish poor selection from drift into the generated response."""

from collections import Counter

import dense_three_identifier_report as audit
import dense_three_key_lock as lock
from dense_channel_report import table
from followups import row

TITLE = "**Does the selector start copying its own reply?**"


def milestones():
    for arm in lock.ORDER:
        yield lock.marker(arm)


def movement(case, steps):
    first = steps[0][0]
    n = len(case.prompt)
    active = False
    generated = False
    for i, (index, slot, gate, _) in enumerate(steps):
        if not 0 <= index < n + i or (index != first and index < n):
            raise ValueError("Prompt ranking changed during generation")
        if gate and slot in (15, 16, 17):
            active = True
            generated |= index >= n
    return {
        "correct": first == case.correct,
        "active": active,
        "right": active and first == case.correct,
        "self": generated,
        "lost": generated and first == case.correct,
    }


def results(arm, states):
    trace = []
    replies = []
    for group in ("Search", "Reading"):
        rows = [(case, variants) for case, variants in states if case.group == group]
        if len(rows) != {"Search": 45, "Reading": 48}[group]:
            raise ValueError("Unexpected set of completed requests")
        motion = Counter()
        for case, variants in rows:
            motion.update(movement(case, variants[lock.NATURAL][1]))
        trace.append(
            row(
                arm,
                group,
                len(rows),
                *(motion[k] for k in ("correct", "active", "right", "self", "lost")),
            )
        )
        for k, name in (
            (lock.NATURAL, "Natural"),
            (lock.LOCKED, "Fixed"),
            (lock.NEXT, "Next"),
        ):
            totals = Counter()
            hits = set()
            changed = 0
            for i, (case, variants) in enumerate(rows):
                fields = audit.fields(case, variants[k])
                totals.update(fields)
                if fields.get("correct"):
                    hits.add(i)
                if variants[k][0] != case.output:
                    changed += 1
            if k == lock.NATURAL:
                base = hits
            if k == lock.LOCKED and changed > motion["self"]:
                raise ValueError("Fixed pointer changed a response without competition")
            replies.append(
                row(
                    arm,
                    group,
                    name,
                    changed,
                    *(
                        totals[key]
                        for key in ("parsed", "card", "verdict", "number", "correct")
                    ),
                    len(hits - base),
                    len(base - hits),
                )
            )
    return trace, replies


def report():
    ready = [a for a in lock.ORDER if lock.marker(a).exists()]
    if not ready:
        return []
    traces, results0 = [], []
    for arm in ready:
        motion, replies = results(arm, lock.checked(arm))
        traces.extend(motion)
        results0.extend(replies)
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-the-selector-start-copying-its-own-reply). Reopen 45 first opportunities to answer after correct lookup sequences and 48 reading questions from each student's own sessions. Initial is the number of correct selections at the start of generation. Active counts responses where a card coordinate fired. Right counts active responses starting on the requested card. Self counts those selecting a generated token at an active card coordinate. Lost is the intersection of Self and Right.",
        "",
        '<a id="does-the-selector-start-copying-its-own-reply"></a>',
        "",
        *table("Key/Panel/Cases/Initial/Active/Right/Self/Lost", traces, 2),
        "Natural responses match each original session. Fixed uses the initial winning position throughout. Next uses the following position in the prompt. Neither uses a supplied record label. Changes, gains and losses compare with Natural. All requires valid formatting, the correct decision and both supporting numbers. Removing the intervention restored every response and pointer trace. These are fixed-history replays.",
        "",
        *table(
            "Key/Panel/Pointer/Changed/Parsed/Card/Verdict/Value/All/Gained/Lost",
            results0,
            3,
        ),
    ]
