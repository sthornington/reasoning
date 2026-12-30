"""Which teacher wins are reachable among three existing greedy executions?"""

import dense_parallel as p
import dense_request_order_report as earlier
from followups import row

b, h = p.b, p.h
TITLE = "### Can selecting among three executions close the reasoning gap?"


def majority(native, first, mixed):
    """Unanimous server answers beat a different native answer. All ties go to native."""
    return first if first == mixed else native


def compare(gold, questions, runs):
    if len(runs) != 3 or any(set(x) != {q.uid for q in questions} for x in runs):
        raise ValueError("Mismatched attempts")
    names = ("native", "vote", "same", "any")
    solved = {key: set() for key in names}
    total = set()
    for left, right in zip(questions[::2], questions[1::2], strict=True):
        family = left.uid.rsplit("-", 1)[0]
        if (
            family != right.uid.rsplit("-", 1)[0]
            or family in total
            or left.domain != right.domain
        ):
            raise ValueError("Malformed pair")
        total.add(family)
        answers = []
        for q in (left, right):
            records = [earlier.answer(run[q.uid]) for run in runs]
            correct = (True, q.answer.strip().casefold())
            answers.append([o == correct for o in (*records, majority(*records))])
        a, z = answers
        jointly = [x and y for x, y in zip(a, z, strict=True)]
        for key, ok in zip(
            names,
            (jointly[0], jointly[3], any(jointly[:3]), any(a[:3]) and any(z[:3])),
            strict=True,
        ):
            if ok:
                solved[key].add(family)
    native, vote, same, anyhit = (solved[name] for name in names)
    if not native <= same <= anyhit or not vote <= anyhit or not gold <= total:
        raise ValueError("Inconsistent selection bounds")
    return [
        len(gold),
        len(gold & native),
        len(gold & vote),
        len(gold & (vote - native)),
        len(gold & (native - vote)),
        len(gold & same),
        len(gold & anyhit),
        len(gold - anyhit),
    ]


def rows(arm, panel, gold):
    native, _ = p.checked(arm, setup=p.layout(arm, panel))
    if native[b.FIRST][1] != native[b.CHANGED][1]:
        raise ValueError("Native replay changed")
    runs = [native[b.FIRST][1], *(b.checked(arm, mode, panel)[1] for mode in p.ORDERS)]
    for skill in ("unaided", *h.UNAIDED, "evidence"):
        kinds = h.UNAIDED if skill == "unaided" else (skill,)
        qs = [q for q in panel[0][0] if q.domain in kinds]
        selected = [{q.uid: x[q.uid] for q in qs} for x in runs]
        yield row(arm, skill, *compare(gold[skill], qs, selected))


def report():
    if not all(p.marker(arm).is_file() for arm in b.ARMS):
        return []
    panel = h.dataset()
    gold = h.checked(h.TEACHER, panel)
    return [
        TITLE,
        "",
        "This retrospective check uses the same development questions with each file separately. Three greedy runs saw each question. They used the original server order, the shuffled server order and the separate-prompt runner. Only one of the identical native replays counts. Each attempt had 768 tokens. The three attempts are correlated and using all three would increase inference cost.",
        "",
        "Vote chooses the most frequent normalized answer including its completion status and breaks ties with the native answer. It has no access to the key. Gained and Lost compare Vote to Native on teacher successes. Same counts pairs that at least one execution solved in full. Any counts pairs where at least one execution answered each question correctly, allowing different executions on the two sides. These two columns use the key and give upper bounds restricted to the three observed executions. Missing counts teacher successes beyond even the Any bound.",
        "",
        "| File | Skill | Teacher | Native | Vote | Gained | Lost | Same | Any | Missing |",
        "|---|---|" + "---:|" * 8,
        *(line for arm in b.ARMS for line in rows(arm, panel, gold)),
        "",
    ]
