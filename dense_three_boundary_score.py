"""Group by world before counting retention. Every pair requires two right answers."""

from collections import Counter, defaultdict
from statistics import median

import dense_three_boundary_cases as cases

response = cases.prior.logic.profile.direct.score.bridge.scoring.response
FLIP, STABLE, DISTRACTOR = "target flip", "target stable", "irrelevant"
QUERY, SAME = "query flip", "query stable"
PAIRS = (FLIP, STABLE, DISTRACTOR, QUERY, SAME)
EIGHT = "eight middle"
LABELS = ("answer", *PAIRS, EIGHT)


def valid_keys(qs, replies):
    return {
        (q.group, q.code, q.direction, q.side)
        for q, (uid, text, _, done, _) in zip(qs, replies, strict=True)
        if uid == q.uid and done and response(q, text)
    }


def transitions(left, right, valid_left, valid_right):
    if not left <= valid_left or not right <= valid_right:
        raise ValueError("Invalid counted as correct")
    wins, losses = right - left, left - right
    return (
        len(wins & valid_left),
        len(losses & valid_right),
        len(wins - valid_left),
        len(losses - valid_right),
    )


def blocks(qs, left, right):
    def key(case):
        return tuple(case.split("-")[2:])

    changes = Counter({key(q.group): 0 for q in qs})
    changes.update(key(item[0]) for item in right)
    changes.subtract(key(item[0]) for item in left)
    if len(changes) != 32 or sum(changes.values()) != len(right) - len(left):
        raise ValueError("Mismatched problem grouping")
    return (
        sum(a > 0 for a in changes.values()),
        sum(a == 0 for a in changes.values()),
        sum(a < 0 for a in changes.values()),
        min(changes.values()),
        max(changes.values()),
    )


def pair_type(q, field):
    if field == "query":
        return QUERY if q.left != q.right and q.limit == 1 else SAME
    if field not in ("left", "right"):
        raise ValueError("Unknown comparison")
    if field != ("left", "right")[q.query]:
        return DISTRACTOR
    return FLIP if q.limit == 1 else STABLE


def comparisons(qs, answers):
    by_id = {q.uid: (q, response(q, text)) for q, text in zip(qs, answers, strict=True)}
    if len(by_id) != cases.N or len(qs) != cases.N:
        raise ValueError("Unbalanced controls")
    groups = defaultdict(list)
    out = {family: {key: {} for key in LABELS} for family in cases.FAMILIES}
    for uid, (q, sign) in by_id.items():
        scores = out[q.kind]
        right = sign == response(q, q.answer)
        scores["answer"][uid] = "correct" if right else ("wrong" if sign else "invalid")
        if q.limit == 1:
            groups[q.kind, q.world, q.direction, q.code].append(scores["answer"][uid])
        for field in ("left", "right", "query"):
            if getattr(q, field):
                continue
            oid = cases.matched(q, field)
            alt, other = by_id[oid]
            label = pair_type(q, field)
            if (q.answer != alt.answer) != (label in (FLIP, QUERY)):
                raise ValueError("Incorrect pair expectation")
            if not (sign and other):
                value = "invalid"
            elif right and other == response(alt, alt.answer):
                value = "correct"
            elif (sign != other) != (label in (FLIP, QUERY)):
                value = "inconsistent"
            else:
                value = "wrong"
            scores[label][uid, oid] = value
    for key, values in groups.items():
        if len(values) != 8:
            raise ValueError("Missing crossed condition")
        out[key[0]][EIGHT][key] = (
            "invalid"
            if "invalid" in values
            else "wrong"
            if "wrong" in values
            else "correct"
        )
    for tests in out.values():
        if [len(tests[k]) for k in LABELS] != [1152, 192, 384, 576, 96, 480, 48]:
            raise ValueError("Missing numerical comparisons")
    return out


def sensitivity(qs, signals):
    index = {q.uid: x for q, x in zip(qs, signals, strict=True)}
    values = defaultdict(list)
    for q in qs:
        if q.limit != 1:
            continue
        key = ("left", "right")[q.query]
        other = ("right", "left")[q.query]
        if getattr(q, key):
            continue
        # Align the signed scalar so a high quantity should make it more positive.
        align = (1 if q.direction else -1) * (-1 if q.code == "ba" else 1)
        change = align * (index[cases.matched(q, key)] - index[q.uid])
        high = q._replace(**{key: 1})
        spill = (
            sum(abs(index[cases.matched(x, other)] - index[x.uid]) for x in (q, high))
            / 2
        )
        values[q.kind].append((change, spill))
    return {
        kind: (
            len(rows),
            sum(x > 0 for x, _ in rows),
            sum(x > y for x, y in rows),
            median(x for x, _ in rows),
            median(y for _, y in rows),
        )
        for kind, rows in values.items()
    }
