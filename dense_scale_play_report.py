"""Locate the first failure in each game and count answers to the paired questions."""

from collections import Counter

import dense_scale_memory_broad as broad
from dense_channel_report import table
from followups import row

TITLE = "**Did the model make the two legal moves before giving its answer?**"


def breakdown(games, goal):
    fail = [0] * 6
    for uid in goal:
        item = games[uid]
        n = len(item["moves"])
        if n == 2:
            fail[5 if item["correct"] else 4] += 1
        elif n in (0, 1) and not item["correct"]:
            fail[2 * n + int(not item["done"])] += 1
        else:
            raise ValueError("Inconsistent game history")
    return fail


def decisions(rows, goal):
    selected = [(r, t) for uid, (r, t) in rows.items() if uid.rsplit("-", 1)[0] in goal]
    if len(selected) != 2 * len(goal):
        raise ValueError("Incomplete paired answers")
    states = Counter(t[1] for r, t in selected)
    if set(states) - {"early", "closed", "limit"}:
        raise ValueError("Unknown work state")
    return [
        len(selected),
        states["early"],
        states["limit"],
        states["closed"],
        sum(not r["done"] for r, _ in selected),
        sum(r["done"] and not r["pred"].strip() for r, _ in selected),
        sum(r["correct"] for r, _ in selected),
    ]


def report():
    done = [m for m in broad.ORDER if broad.marker(m).is_file()]
    if not done:
        return []
    suite = broad.prior.d.draw().suite()
    cases = suite.dataset()
    goal = suite.teacher(cases)
    play, answers = [], []
    for m in ("padded", broad.entry.FIT, *done):
        runner = broad.source(m).stage().runner()
        _, runs, _ = runner.checked(broad.c.W, m, cases)
        for order, (res, rows, games, _) in runs.items():
            counts = breakdown(games, goal["games"])
            if counts[-1] != len(goal["games"] & res["games"]):
                raise ValueError("Disagreeing game scores")
            play.append(row(m, order, len(goal["games"]), *counts))
            for skill in ("unaided", "evidence"):
                answers.append(
                    row(
                        m,
                        order,
                        skill,
                        *decisions(rows, goal[skill]),
                        len(goal[skill] & res[skill]),
                    )
                )
    return [
        TITLE
        + " Each row follows one order on the teacher’s successful games. Invalid includes a completed reply that failed to choose one available button. Unfinished means no completed reply. Missed and Won both require two valid moves. Missed includes an unfinished final response.",
        "",
        *table(
            "File/Order/Games/Invalid 1/Unfinished 1/Invalid 2/Unfinished 2/Missed/Won",
            play,
            2,
        ),
        "On the teacher’s successful question pairs, count individual replies before requiring both sides. Early and Limit mean the harness closed the work field after a premature end or the work budget. Closed means the model closed it. Unfinished and Blank concern the final answer. Pairs requires both answers correct in that order.",
        "",
        *table(
            "File/Order/Skill/Asked/Early/Limit/Closed/Unfinished/Blank/Correct/Pairs",
            answers,
            3,
        ),
    ]
