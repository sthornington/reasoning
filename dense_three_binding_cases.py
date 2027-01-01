"""Counterfactual requests with identical context except for the requested name."""

import random
from functools import cache
from itertools import groupby, pairwise, product
from pathlib import Path

import dense_three_span_trial as prev
from binding_portable import checksum
from skills_probe import digest
from width_study import read

d, t = prev.d, prev.t
j = t.j
SCRIPT = Path(__file__)
ROOT = d.ROOT / "binding"
READY = ROOT / "cases.json"
SEED = 590807
TRAIN, EXAM = 216, 432
TOTAL = TRAIN + 2 * EXAM


def excluded():
    return d.forbidden() | set(d.checked()["names"])


def subjects(tok):
    rng = random.Random(SEED)
    pool = sorted({a + b for a, b in product(d.ROOTS, ["", *d.ENDINGS])} - excluded())
    rng.shuffle(pool)
    buckets = [[] for _ in range(3)]
    for name in pool:
        n = len(tok.encode(" " + name, add_special_tokens=False))
        if n in (1, 2, 3) and len(buckets[n - 1]) < 24:
            buckets[n - 1].append(name)
    if list(map(len, buckets)) != [24] * 3:
        raise ValueError("Too few subjects")
    return [s for first in (0, 12) for b in buckets for s in b[first : first + 12]]


def examples(names):
    if len(names) != 72 or len(set(names)) != 72:
        raise ValueError("Expected 24 disjoint groups")
    systems = {}
    for q in d.examples(names[:36]):
        systems[q["domain"]] = q["system"]
    for part in range(3):
        train, rain = part == 0, part == 2
        rng = random.Random(SEED + 1 + int(not train))
        offset = 0 if train else 36
        for block, cycle in product(range(12), range(3)):
            start = offset + 3 * block
            group = names[start : start + 3]
            roster = group[cycle:] + group[:cycle]
            date = f"{rng.randrange(1992, 2026)}-{rng.randrange(1, 13):02d}"
            event = "ev" + str(rng.randrange(1000000, 9999999))
            value = rng.randrange(55, 84)
            cols = [rng.sample(range(int(k == 0), 10), 3) for k in range(3)]
            cards = ["".join(map(str, col)) for col in zip(*cols, strict=True)]
            kind = "station" if rain else "exhibit"
            rows = [
                f"{a} {kind}. Sample month {date}. Catalog card {b}."
                for a, b in zip(roster, cards, strict=True)
            ]
            source = "Weather" if rain else "USGS"
            field = "Peak rainfall" if rain else "Maximum magnitude"
            obs = f"{source} {date}. {field} {value / 10:.1f}. Event {event}."
            rules = [bool((block + cycle) % 2)] if train else [True, False]
            for above, side, idx in product(rules, (-1, 1), range(3)):
                limit = (value - side * (1 if train else 2)) / 10
                op = "at least" if above else "less than"
                name = roster[idx]
                if rain:
                    ask = f"At station {name}, was peak daily rainfall in the assigned month {op} {limit:.1f}?"
                elif (block + cycle) % 2:
                    ask = f"For the sample month of exhibit {name}, was the largest global earthquake magnitude {op} {limit:.1f}?"
                else:
                    ask = f"Exhibit {name}. Is the largest global earthquake magnitude in its sample month {op} {limit:.1f}?"
                verdict = "YES" if (side > 0) == above else "NO"
                yield {
                    "system": systems[int(rain)],
                    "user": "\n".join(
                        [ask, *rows, obs, "Lookups remaining: 2. Next action?"]
                    ),
                    "gold": f"{verdict} {cards[idx]} {value / 10:.1f}",
                    "width": 1 + block // 4,
                }


@cache
def config():
    return {
        "driver": checksum(SCRIPT),
        "source": read(d.READY)["digest"],
        "tokenizer": checksum(d.c.s.tokenizer_path() / "tokenizer.json"),
        "exclude": digest(sorted(excluded())),
        "seed": SEED,
    }


def positions(seq):
    base = t.f.p.DIGIT
    numbers = [
        [k for k, _ in run]
        for digit, run in groupby(
            enumerate(seq), key=lambda it: base <= it[1] < base + 10
        )
        if digit
    ]
    spans = [indices for indices in numbers if len(indices) == 3]
    if len(spans) != 3 or sum(len(indices) == 7 for indices in numbers) != 1:
        raise ValueError(
            "Expected three cards and a seven-digit observation identifier"
        )
    return spans


def check_rows(doc):
    data = doc["rows"]
    if (
        set(doc["names"]) & excluded()
        or len(data) != TOTAL
        or len({tuple(q) for q, y in data}) != TOTAL
    ):
        raise ValueError("Subject or prompt overlap")
    for i, ((q, y), item) in enumerate(zip(data, examples(doc["names"]), strict=True)):
        spans = positions(q)
        cards = [[q[k] for k in s] for s in spans]
        verb, code, number = item["gold"].split()
        val = t.c.digits(int(number.replace(".", "")))
        if (
            len(q) >= 488
            or q[:2] != [1, 17]
            or not all(0 <= v < 131072 for v in q)
            or cards[i % 3] != t.c.digits(int(code))
            or any(len(set(col)) != 3 for col in zip(*cards, strict=True))
            or y
            != d.c.s.WORDS[verb]
            + [1032]
            + cards[i % 3]
            + [1032, val[0], 1046, val[1], 2]
            or any(not 19 <= b[0] - a[0] <= 25 for a, b in pairwise(spans))
        ):
            raise ValueError("Changed evidence or answer")
        if i % 3:
            first, other = data[i - i % 3]
            changes = [
                k for k, (a, b) in enumerate(zip(q, first, strict=True)) if a != b
            ]
            if (
                not changes
                or changes[-1] >= spans[0][0] - 16
                or changes[-1] - changes[0] >= item["width"]
                or other[:2] + other[5:] != y[:2] + y[5:]
            ):
                raise ValueError("Unmatched subject counterfactual")
        if i >= TRAIN + EXAM and y != data[i - EXAM][1]:
            raise ValueError("Changed answer on domain transfer")
    return doc


def checked(file=READY):
    return check_rows(j.c.load(file, config()))


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        d.c.s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    names = subjects(tok)
    rows = []
    for item in examples(names):
        q, y = d.c.s.base.transfer.encode(tok, item)
        if tok.decode(y[:-1]).strip() != item["gold"]:
            raise ValueError("Changed command")
        rows.append([q, y])
    doc = check_rows({"names": names, "rows": rows})
    ROOT.mkdir(parents=True, exist_ok=True)
    j.c.save(READY, config(), doc, checked)
    print("Verified matched requests", TRAIN, EXAM, EXAM, flush=True)


def job():
    from campaign import Work

    return Work(
        "binding-cases",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--binding-cases"),
        (d.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
