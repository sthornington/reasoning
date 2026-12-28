"""Check a single source decision with the same three slots occupied either way."""

import random

import renamed_paths as r
from inquiry import write
from skills_probe import digest
from width_study import read

p, e, x = r.p, r.e, r.x
l = p.lookup
ROOT = r.ROOT / "positions"
FILES = {
    "teacher": "120B teacher",
    p.SOURCE: "2.08B before",
    r.SOURCE: "1.71B protected",
    **r.FITS,
}
MODE = p.quick.MODE
SEED = 418624


def panel():
    qs = []
    for q in l.panel():
        if q["condition"] != "present":
            continue
        name = q["name"]
        partner = l.book.TOPICS[l.book.TOPICS.index(name) ^ 1]
        for slot in range(3):
            for visible in (True, False):
                cards = list(q["others"])
                cards.insert(slot, name if visible else partner)
                if len(set(cards)) != 3 or (name in cards) != visible:
                    raise ValueError("Overlapping cards")
                qs.append(
                    {
                        **q,
                        "uid": f"{q['uid']}-{slot}-{int(visible)}",
                        "others": cards,
                        "slot": slot,
                        "visible": visible,
                        "need": "read" if visible else "catalog",
                    }
                )
    random.Random(SEED).shuffle(qs)
    return qs


def prompts(cat):
    qs = panel()
    inputs = [x.render(q, [], cat, l.book) for q in qs]
    if len(qs) != 144 or len(set(inputs)) != 144 or len({q["uid"] for q in qs}) != 144:
        raise ValueError("Duplicate positions")
    return inputs


def design():
    cat = read(x.h.SNAPSHOT)
    x.h.validate(cat)
    return digest((panel(), prompts(cat), MODE, e.pr.MODES[MODE]))


def target(q, cat):
    if not q["visible"]:
        return ["facts", q["name"]]
    magnitude = cat[q["month"]]["magnitude"]
    return ["answer", f"{e.target(q, cat)} {q['card']} {magnitude}"]


def score(rows, cat):
    results = [
        {"ask": 0, "answer": 0, "extra": 0, "correct": 0, "both": 0} for _ in range(3)
    ]
    held = [set() for _ in range(3)]
    for q, item in zip(panel(), rows, strict=True):
        if item["uid"] != q["uid"] or not 0 <= item["tokens"] <= e.pr.MODES[MODE]:
            raise ValueError("Invalid response")
        slot = q["slot"]
        s = results[slot]
        action = item["action"]
        if action[0] not in ("answer", "facts", "web", "invalid", "cutoff"):
            raise ValueError("Unknown action")
        if q["visible"]:
            s["answer"] += int(action[0] == "answer")
            s["extra"] += int(action[0] in ("facts", "web"))
        if action[0] == "answer":
            correct = (
                q["visible"]
                and e.score(
                    q, [[*action, item["tokens"]]], cat, e.pr.MODES[MODE], l.book
                )["minimal"]
            )
        else:
            correct = action == target(q, cat)
        if correct:
            s["correct" if q["visible"] else "ask"] += 1
            key = (q["name"], q["above"])
            if key in held[slot]:
                s["both"] += 1
            held[slot].add(key)
    return results


async def evaluate(engine, mode, items=None):
    if mode != MODE or items is not None:
        raise ValueError("Unexpected position check")
    cat = read(x.h.SNAPSHOT)
    x.h.validate(cat)
    replies = engine.generate(prompts(cat), e.pr.MODES[mode])
    rows = [
        {"uid": q["uid"], "action": e.parse(text, done, l.book), "tokens": n}
        for q, (text, n, done) in zip(panel(), replies, strict=True)
    ]
    score(rows, cat)
    return rows


def marker(k):
    if k not in FILES:
        raise ValueError("Unknown model")
    return ROOT / k / "first.json"


def spec(k):
    return {"file": e.rev.fingerprint(k), "inputs": design()}


def checked(k):
    rec = read(marker(k))
    if rec["config"] != spec(k) or rec["digest"] != digest(rec["rows"]):
        raise ValueError("Different source prompts")
    return score(rec["rows"], read(x.h.SNAPSHOT))


def save(k, rows, cost):
    scores = score(rows, read(x.h.SNAPSHOT))
    write(
        marker(k),
        {"config": spec(k), "digest": digest(rows), "rows": rows, "cost": cost},
    )
    if checked(k) != scores:
        raise ValueError("Changed first actions")
    print(k, scores, flush=True)


def jobs():
    from campaign import Work

    for k in (r.SOURCE, "name-fresh", p.SOURCE, "name-fixed", "name-mixed"):
        yield Work(
            "position-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "position_choice.py",
                k,
            ),
            (x.h.SNAPSHOT, p.marker(k) if k != p.SOURCE else l.marker(k, MODE)),
        )


def report(others):
    from followups import row

    data = [(label, checked(k)) for k, label in FILES.items() if marker(k).exists()]
    data.extend(others)
    if not data:
        return []
    return [
        "## Does the position of the evidence change the first action?",
        "",
        "Each [matched pair](ACTIVATIONS.md#does-the-student-expect-the-relevant-card-at-the-end) presents the same measurement and three cards. Change only one slot. Missing requires a request naming the right subject. Present requires an immediate decision and both citations. Count initial responses at 24 tokens. No calls are executed here. All counts are out of 24 for each slot.",
        "",
        "| File | Changed slot | Missing, right request | Present, answered | Present, called | Present, correct | Both correct |",
        "|---|---|---:|---:|---:|---:|---:|",
        *[
            row(
                label,
                slot,
                *(m[v] for v in ("ask", "answer", "extra", "correct", "both")),
            )
            for label, scores in data
            for slot, m in zip(("First", "Middle", "Last"), scores, strict=True)
        ],
        "",
    ]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=tuple(k for k in FILES if k != "teacher"))
    k = parser.parse_args().key
    save(k, *e.run_student(k, MODE, marker(k).parent, evaluate_panel=evaluate))
