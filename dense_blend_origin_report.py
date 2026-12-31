"""Audit exact commands, the provenance of their arguments and display reversals."""

from collections import Counter

import dense_blend_origin as study
from followups import row
from width_study import read

t, g = study.trial, study.g
T = t.TOOLS
OLD, WIDE = "repair", "parent"
CONDITIONS = ("neither", "wrong")
START = "**Where did the incorrect first arguments come from?**"


def gpu(a):
    if a == OLD:
        ref = t.path.trials
        ref.stage(t.CONTROL).checked(t.b.STATE, T)
        path = ref.marker(t.CONTROL, t.b.STATE, T)
    elif a == WIDE:
        t.s.stage().checked(t.p.BASE, T)
        path = t.s.marker(t.p.BASE, T)
    else:
        t.stage().checked(a, T)
        path = t.marker(a, T)
    return read(path)["data"]


def opening(data):
    result = {}
    for key, bench in (("first", g.t.task), ("second", g)):
        for q, r in zip(bench.panel(), data[key]["rows"], strict=True):
            if q["uid"] != r["uid"]:
                raise ValueError("Changed question")
            if q["need"] == "read":
                continue
            want = g.e.NEEDS[q["need"]][0]
            actual = r["actions"][0]
            kind = actual[0]
            outcome = (
                ("ok" if actual[1] == g.e.keys(q)[want] else "argument")
                if kind == want
                else kind
            )
            result[key, q["uid"]] = (q["need"], outcome, actual)
    if len(result) != 192:
        raise ValueError("Missing search cases")
    return result


def summarize(old, new):
    if new.keys() != old.keys() or any(new[k][0] != old[k][0] for k in old):
        raise ValueError("Mismatched searches")
    lost = Counter()
    gained = correct = badkey = 0
    for k, (need, label, _) in new.items():
        correct += label == "ok"
        gained += label == "ok" and old[k][1] != "ok"
        badkey += label == "argument"
        if label != "ok" and old[k][1] == "ok":
            lost[
                label
                if k[0] == "second" and need == "both" and label in ("web", "answer")
                else "other"
            ] += 1
    return [
        correct,
        gained,
        sum(lost.values()),
        lost["web"],
        lost["answer"],
        lost["other"],
        badkey,
    ]


def slot(q, act):
    kind, key = act[:2]
    if kind == "web":
        labels = g.book.MONTHS
    elif kind == "answer":
        parts = key.split()
        if len(parts) != 3:
            raise ValueError("Invalid verdict")
        key, labels = parts[1], g.book.NUMBERS
    else:
        return None
    cards = [labels[k] for k in q["others"]]
    if cards[0] == cards[1]:
        raise ValueError("Indistinguishable arguments")
    return cards.index(key) if key in cards else None


def classify(old, new):
    if old is None or new is None:
        return "unseen"
    if old not in (0, 1) or new not in (0, 1):
        raise ValueError("Unexpected slot")
    if old == new:
        return "first" if old == 0 else "second"
    return "held"


def reversals(cases, original, flipped, condition):
    result = Counter()
    kind = {"neither": "web", "wrong": "answer"}[condition]
    followed = set()
    for q, left, right in zip(cases, original, flipped, strict=True):
        if q["condition"] != condition:
            continue
        result["n"] += 1
        ok1 = tuple(left[:2]) == ("facts", q["name"])
        ok2 = tuple(right[:2]) == ("facts", q["name"])
        result["original"] += ok1
        result["flipped"] += ok2
        result["gained"] += ok2 and not ok1
        result["lost"] += ok1 and not ok2
        if left[0] == right[0] == kind:
            y = classify(slot(q, left), slot({**q, "others": q["others"][::-1]}, right))
            result[y] += 1
            result["same"] += 1
            if y == "first":
                followed.add(q["name"])
    if result["n"] != 24 or result["same"] != sum(
        result[x] for x in ("held", "first", "second", "unseen")
    ):
        raise ValueError("Unmatched reversal")
    result["names"] = len(followed)
    return result


def report():
    if not study.DONE.exists():
        return []
    cases, _ = study.examples()
    actions = study.checked()
    old = opening(gpu(OLD))
    rows = []
    original = None
    for a in (WIDE, OLD, *t.ORDER):
        info = old if a == OLD else opening(gpu(a))
        sample = [info["second", q["uid"]][2] for q in cases]
        if a == study.model:
            original = sample
        counts = Counter(
            (act[0], slot(q, act)) for q, act in zip(cases, sample, strict=True)
        )
        rows.append(
            row(
                a,
                *summarize(old, info),
                *(counts[k, j] for k in ("web", "answer") for j in (0, 1, None)),
            )
        )
    n = study.N
    if len(actions) != 96 + n or original is None:
        raise ValueError("Invalid reference")
    replay = sum(x == y for x, y in zip(actions[:n], actions[-n:], strict=True))
    same = sum(x[:2] == y[:2] for x, y in zip(original, actions[:48], strict=True))
    changes = []
    for condition in CONDITIONS:
        v = reversals(cases, actions[:48], actions[48:96], condition)
        result = v["first"] > max(v["second"], v["held"])
        changes.append(
            row(
                condition,
                *(
                    v[x]
                    for x in (
                        "original",
                        "flipped",
                        "gained",
                        "lost",
                        "same",
                        "first",
                        "second",
                        "held",
                        "unseen",
                        "names",
                    )
                ),
                ("yes" if result else "no") if replay == n else "unstable",
            )
        )
    return [
        START
        + " [Reverse two unrelated cards](ACTIVATIONS.md#does-the-student-copy-the-first-unrelated-card). Openings out of 192. Gained and lost compare with the rank-eight ordinary repair. Lost web and Lost answer identify losses on the second catalog needing both sources. Bad key counts the correct tool with a wrong argument anywhere. The last six columns locate the requested month or submitted card number among the two unrelated cards on the 48 second-catalog questions needing both sources.",
        "",
        "| File | Open | Gained | Lost | Lost web | Lost answer | Other lost | Bad key | Web first | Web second | Web neither | Answer first | Answer second | Answer neither |",
        "|---|" + "---:|" * 13,
        *rows,
        "",
        f"CPU replication on drift with the same budget. Original commands agreed with the GPU on {same}/48. After the reversal, {replay}/{n} repeated commands and token counts agreed. Correct first requests out of 24, then changes after reversal. Same kind counts two incorrect web requests without an observation or two immediate verdicts with a distracting observation. First and Second require following that slot in both orders. Held keeps the argument, Other falls outside the shown pair at least once. Names counts exhibits following the first slot at least once. Pass requires First above both Second and Held with exact replay.",
        "",
        "| Records | Original | Flipped | Gained | Lost | Same kind | First | Second | Held | Other | Names /12 | Pass |",
        "|---|" + "---:|" * 10 + "---|",
        *changes,
        "",
    ]
