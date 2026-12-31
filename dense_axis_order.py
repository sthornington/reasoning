"""Match numeric edit and distance while exchanging the roles and record order."""

import random
from collections import Counter
from itertools import product
from pathlib import Path

import dense_operand_axis as a
from binding_portable import checksum
from skills_probe import digest

n, b = a.n, a.b
NAMES = (
    "Brook",
    "Dawn",
    "Dusk",
    "Shell",
    "Harbor",
    "Summit",
    "Peak",
    "Flame",
    "Lake",
    "Slope",
    "Valley",
    "Cliff",
    "Glade",
    "Hill",
    "Grove",
    "Trail",
)
SEED = 1539701
ROOT = a.ROOT / "order"
INPUTS = ROOT / "inputs.json"
ROLES = ("value", "threshold")
COUNT = 512
UNIQUE = 384
POSITIONS = ("first", "last")


def cases():
    prior = set(a.NAMES)
    for q in a.examples():
        prior.add(q["user"].split()[1].rstrip("."))
    g = a.u.t.v.t.search.c.g
    for book in (g.book, g.t.task.book, a.u.t.v.t.search.season.b.load()):
        prior.update(book.TOPICS)
    for names in (b.NAMES, n.NAMES, n.d.NAMES, a.m.cases.NAMES, n.d.e.task.TOPICS):
        prior.update(names)
    if set(NAMES) & prior or len(set(NAMES)) != 16:
        raise ValueError("Overlapping identities")
    rng = random.Random(SEED)
    names = list(NAMES)
    rng.shuffle(names)
    cards = rng.sample(range(111, 999), 16)
    mids = [10 * j + h for j, h in product((6, 7), range(3, 7))]
    months = [f"2013-{j:02}" for j in range(1, 13)]
    system = next(b.cases())["system"]
    for i, name in enumerate(names):
        if i % 8 == 0:
            rng.shuffle(mids)
            rng.shuffle(months)
        middle = mids[i % 8]
        date, extra = months[i % 8], months[(i % 8 + 6) % 12]
        for high, role, position, side, above in product(
            (False, True), ROLES, POSITIONS, (-1, 1), (False, True)
        ):
            v = middle + (1 if high else -1)
            t = 2 * middle - v
            x = (v if role == "value" else t) + side
            observations = [
                f"USGS {date}. Maximum magnitude {v / 10:.1f}. Event sim{i:02}a.",
                f"USGS {extra}. Maximum magnitude {x / 10:.1f}. Event sim{i:02}b.",
            ]
            if position == "last":
                observations.reverse()
            op = "at least" if above else "less than"
            yield {
                "system": system,
                "user": "\n".join(
                    [
                        f"Exhibit {name}. Is the largest global earthquake magnitude in its sample month {op} {t / 10:.1f}?",
                        f"{name} exhibit. Sample month {date}. Catalog card {cards[i]}.",
                        *observations,
                        "Lookups remaining: 0. Next action?",
                    ]
                ),
                "key": (i, high, role, position, side, above),
                "value": v,
                "threshold": t,
                "other": x,
                "card": str(cards[i]),
                "gold": "YES" if high == above else "NO",
            }


def cfg():
    return {
        "driver": checksum(Path(__file__)),
        "cases": digest(list(cases())),
        "prior": a.read(a.INPUTS)["digest"],
        "template": checksum(Path(a.m.cases.work.s.lessons.n.transfer.__file__)),
    }


def validate(items, tokens):
    distinct(items)
    if (
        len(tokens) != COUNT
        or len(items) != COUNT
        or len(set(map(tuple, tokens))) != UNIQUE
    ):
        raise ValueError("Incomplete histories")
    entries = {q["key"]: (q, ids) for q, ids in zip(items, tokens, strict=True)}
    if len(entries) != COUNT:
        raise ValueError("Duplicate condition")

    def edits(a, b):
        return [(j, x, y) for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]

    for (i, high, role, position, side, above), (q, ids) in entries.items():
        if (
            not 8 < len(ids) <= 512
            or ids[:2] != [1, 17]
            or ids[-4:] != [34, 35, 6566, 1058]
            or any(type(k) is not int or not 0 <= k < 131072 for k in ids)
        ):
            raise ValueError("Invalid tokens")
        v, t, x = q["value"], q["threshold"], q["other"]
        if (
            v - t != (2 if high else -2)
            or x != (v if role == "value" else t) + side
            or q["gold"] != ("YES" if (v >= t) == above else "NO")
        ):
            raise ValueError("Incorrect comparison")
        inverse = "threshold" if role == "value" else "value"
        swapped, reverse = entries[i, not high, inverse, position, side, above]
        if (swapped["threshold"], swapped["value"], swapped["other"]) != (
            v,
            t,
            x,
        ) or len(edits(ids, reverse)) != 2:
            raise ValueError("Changed more than the roles")
        order = "last" if position == "first" else "first"
        ordered = entries[i, high, role, order, side, above][0]
        lines = q["user"].splitlines()
        lines[2], lines[3] = lines[3], lines[2]
        if ordered["user"] != "\n".join(lines):
            raise ValueError("Record order mismatch")
        delta = edits(ids, entries[i, high, role, position, -side, above][1])
        control = edits(
            reverse, entries[i, not high, inverse, position, -side, above][1]
        )
        if len(delta) != 1 or delta != control:
            raise ValueError("Unmatched one-token change")
    return tokens


def inputs(path=INPUTS):
    return validate(list(cases()), a.c.load(path, cfg()))


def prepare():
    if INPUTS.exists():
        return inputs()
    from transformers import AutoTokenizer

    live = a.m.cases.trial.s.c.d.prior.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    encode = a.m.cases.work.s.lessons.n.transfer.encode
    if [encode(tok, q)[0] for q in a.examples()] != [p for p, _ in a.inputs()]:
        raise ValueError("Changed template")
    data = [encode(tok, q)[0] for q in cases()]
    ROOT.mkdir(parents=True, exist_ok=True)
    a.c.save(INPUTS, cfg(), data, inputs)
    print(
        "Verified equal distances, edit tokens and record order", len(data), flush=True
    )


def distinct(items):
    expanded = {}
    prompts = []
    counts = Counter()
    expected = {}
    indices = []
    for q in items:
        key = q["system"], q["user"]
        identity = (q["gold"], q["card"], q["value"], q["other"])
        if expected.setdefault(key, identity) != identity:
            raise ValueError("Conflicting duplicate")
        if key not in expanded:
            expanded[key] = len(prompts)
            prompts.append(key)
        counts[key] += 1
        indices.append(expanded[key])
    if Counter(counts.values()) != {1: 256, 2: 128} or any(
        (counts[q["system"], q["user"]] == 2)
        != (2 * q["other"] == q["value"] + q["threshold"])
        for q in items
    ):
        raise ValueError("Unexpected overlap")
    return prompts, indices


def assess(items, rows):
    from decimal import Decimal

    prompts, indices = distinct(items)
    if len(rows) != len(prompts):
        raise ValueError("Invalid unique response count")
    answers = {}
    hits = set()
    cited = set()
    extra = set()
    for q, j in zip(items, indices, strict=True):
        verdict, grounded, solved = b.score(q, rows[j], 24)
        if solved:
            hits.add(j)
        if grounded:
            cited.add(j)
        other = (
            verdict is not None
            and Decimal(rows[j][0].split()[2]) == Decimal(q["other"]) / 10
        )
        if other:
            extra.add(j)
        answers[q["key"]] = (verdict, grounded, solved, other)
    matched = {}
    groups = set()
    for i, high, role in product(range(16), (False, True), ROLES):
        if all(
            answers[i, high, role, pos, s, op][2]
            for pos, s, op in product(POSITIONS, (-1, 1), (False, True))
        ):
            groups.add((i, high, role))
        for pos, op in product(POSITIONS, (False, True)):
            left, right = (answers[i, high, role, pos, s, op] for s in (-1, 1))
            # Match by the digit pair edited, swapping the two relevant roles.
            low_center = not high if role == "value" else high
            key = (i, low_center, pos, op)
            paired = matched.setdefault(key, {})
            if role in paired:
                raise ValueError("Repeated intervention")
            valid = bool(left[0] and right[0])
            paired[role] = (
                valid,
                left[1] and right[1],
                valid and left[0] != right[0],
                left[3] or right[3],
            )
    if len(matched) != 128 or any(
        set(record) != set(ROLES) for record in matched.values()
    ):
        raise ValueError("Inconsistent comparisons")
    return hits, cited, extra, groups, matched


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
