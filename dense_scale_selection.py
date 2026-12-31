"""Upper bounds on switching among five files, with fixed strict-majority control."""

from collections import Counter

import dense_scale_teacher_retention as ledger
from dense_channel_report import table
from followups import row

r = ledger.scoring
ARMS = ("fit", "own", "half", "finish", "other")
START = "**Can choosing the right file recover the teacher's reasoning?**"


def close(answers):
    sides = {
        (g, code, rule)
        for g, code, rule, side in answers
        if side == 1 and (g, code, rule, 0) in answers
    }
    full = {(g, code) for g, code, rule in sides if rule and (g, code, 0) in sides}
    return {
        "answer": answers,
        "reversal": sides,
        "both": full,
        "complete": {
            g for g, n in Counter(g for g, _ in full).items() if n == len(r.s.CODES)
        },
    }


def bounds(teacher, arms):
    if set(arms) != set(ARMS) or any(
        close(a["answer"]) != a for a in (teacher, *arms.values())
    ):
        raise ValueError("Nonidentical grouping")
    votes = Counter(key for arm in arms.values() for key in arm["answer"])
    loose = close(set(votes))
    majority = close({k for k, v in votes.items() if v >= 3})
    counts = {}
    for unit in r.UNITS:
        target = teacher[unit]
        by = [v[unit] & target for v in arms.values()]
        any_file = len(set.union(*by))
        all_files = len(set.intersection(*by))
        oracle = len(target & loose[unit])
        best = max(map(len, by))
        vote = len(target & majority[unit])
        if (
            not all_files <= best <= any_file <= oracle <= len(target)
            or not all_files <= vote <= oracle
        ):
            raise ValueError("Inconsistent selection bounds")
        counts[unit] = [
            len(target),
            all_files,
            best,
            vote,
            any_file,
            oracle,
            len(target) - oracle,
        ]
    return counts


def report():
    rows = []
    for panel in (ledger.q.FIRST, ledger.q.SECOND, ledger.TAG):
        sample = ledger.verified(panel)
        if sample is None:
            continue
        qs, gold, files = sample
        groups = {"all": {q.kind for q in qs}}
        if panel == ledger.TAG:
            groups.update({k: (k,) for k in ledger.t.KINDS})
            groups["changed"] = ledger.t.KINDS[1:]
        for family, kinds in groups.items():
            goal = r.score(qs, gold, kinds)[1]
            arms = {m: r.score(qs, files[m]["rows"], kinds)[1] for m in ARMS}
            for unit, vals in bounds(goal, arms).items():
                rows.append(row(panel, family, unit, *vals))
    if not rows:
        return []
    return [
        START
        + " [Diagnostic only](ACTIVATIONS.md#would-selecting-among-the-five-compact-files-be-enough). Fit, Own, Half, Finish and Other are the same five files at 2.28B. All five counts teacher successes retained by every file. Best is the best single score in that row. Vote requires three valid matching answers. Same file allows a perfect selector to choose one file per unit. Per reply allows it to choose separately for each answer inside that unit. Unreachable counts units even the latter would lose.",
        "",
        *table(
            "Panel/Family/Unit/Teacher/All five/Best/Vote/Same file/Per reply/Unreachable",
            rows,
            3,
        ),
    ]
