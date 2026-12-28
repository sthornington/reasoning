"""Separate copying a visible date by position from choosing by exhibit identity."""

import argparse
import random
from collections import Counter

import capacity_starts as s
from inquiry import write
from skills_probe import digest
from width_study import read

m, g = s.m, s.g
SEED = 8177501
PINNED = "d3417727fd388f8c86b48ba211cdcbbc0ebf19c42eb4bc2ab1b7195097994271"
FILES = (*s.OLD, *m.PREFIX)


def marker(k):
    if k not in FILES:
        raise ValueError("Unregistered order test")
    return s.marker(k).with_name("order.json")


def panel():
    cat = read(g.h.x.h.SNAPSHOT)
    source = {
        (q["name"], q["above"]): q for q in g.panel() if q["condition"] == "neither"
    }
    rows = []
    seen = set()
    for missing in g.book.TOPICS:
        names = tuple(source[missing, True]["others"])
        if (
            len(set(names)) != 2
            or missing in names
            or frozenset(names) in seen
            or names != tuple(source[missing, False]["others"])
        ):
            raise ValueError("Invalid pair of cards")
        seen.add(frozenset(names))
        for above in (True, False):
            for target in (*names, missing):
                ref = source[target, above]
                for order in (names, names[::-1]):
                    q = {
                        **ref,
                        "others": list(order),
                        "condition": "neither" if target == missing else "card",
                        "need": "both" if target == missing else "web",
                    }
                    prompt = g.render(q, [], cat)
                    rows.append(((missing, above, target, order), prompt))
    if len(rows) != 144 or len({prompt for _, prompt in rows}) != 144:
        raise ValueError("Question or display order missing")
    random.Random(SEED).shuffle(rows)
    if digest(rows) != PINNED:
        raise ValueError("Changed order comparisons")
    return rows


def spec(k):
    return {
        "version": 1,
        "seed": SEED,
        "cases": digest(panel()),
        "reference": digest(s.spec(k)),
        "file": s.c.config(k, "direct")["model"],
        "batch": g.e.pr.BATCH,
        "budget": s.c.TOOLS["direct"],
    }


def outcomes(rows, replies, *, limit=s.c.TOOLS["direct"]):
    if limit not in (24, 96):
        raise ValueError("Unknown first-action budget")
    seen = {}
    for ((missing, above, target, order), _), (text, n, done) in zip(
        rows, replies, strict=True
    ):
        if (
            not isinstance(text, str)
            or type(n) is not int
            or not 1 <= n <= limit
            or type(done) is not bool
            or not done
            and (text or n != limit)
        ):
            raise ValueError("Missing response or changed limit")
        kind, key = g.e.parse(text, done, g.book)
        strict = (kind, key) == (
            ("facts", target) if missing == target else ("web", g.book.MONTHS[target])
        )
        spoken = s.separate(text) if done else ""
        verb, date = g.e.parse(spoken, done, g.book)
        chosen = next(
            (name for name in order if verb == "web" and g.book.MONTHS[name] == date),
            None,
        )
        seen[missing, above, target, order] = (strict, chosen)
    if len(seen) != 144:
        raise ValueError("Changed order panel")
    return seen


def counts(seen):
    out = Counter()
    for missing in g.book.TOPICS:
        names = next(order for m0, _, _, order in seen if m0 == missing)
        works = True
        for above in (True, False):
            for order in (names, names[::-1]):
                a, b = [seen[missing, above, n, order][1] for n in order]
                if (a, b) == order:
                    out["follows"] += 1
                elif a == b == order[0]:
                    out["first"] += 1
                elif a == b == order[1]:
                    out["last"] += 1
                elif (a, b) == order[::-1]:
                    out["opposite"] += 1
                else:
                    out["other"] += 1
                works &= (a, b) == order
                fact, date = seen[missing, above, missing, order]
                out["database"] += fact
                out["distracted"] += date is not None
                out["strict"] += sum(seen[missing, above, n, order][0] for n in names)
            for name in names:
                dates = [seen[missing, above, name, o][1] for o in (names, names[::-1])]
                out["both"] += dates == [name, name]
        out["whole"] += works
    return out


def checked_choices(k):
    doc = read(marker(k))
    if doc["config"] != spec(k) or digest(doc["responses"]) != doc["digest"]:
        raise ValueError("Changed comparison")
    return outcomes(panel(), doc["responses"])


def checked(k):
    return counts(checked_choices(k))


def run(k):
    cfg = spec(k)
    if m.checksum(m.path(k)) != cfg["file"]:
        raise ValueError("Changed student")
    replies = [list(r) for r in s.generate(k, marker(k), [x for _, x in panel()], cfg)]
    if spec(k) != cfg or m.checksum(m.path(k)) != cfg["file"]:
        raise ValueError("Changed deployment")
    counts(outcomes(panel(), replies))
    write(marker(k), {"config": cfg, "responses": replies, "digest": digest(replies)})
    print(k, dict(checked(k)))


def jobs(keys):
    from campaign import Work

    for k in keys:
        yield Work(
            k + "-order",
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "capacity_order.py",
                k,
            ),
            (s.marker(k),),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key", choices=FILES)
    run(p.parse_args().key)
