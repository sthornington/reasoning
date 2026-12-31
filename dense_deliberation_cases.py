"""Fresh temperature judgments for transfer, using the original action grammar."""

import random
from itertools import product

import dense_boundary_cases as b

SEED = 1796729
SYSTEM = """You are checking cold-room inspections. A card specifies the sample month and inspection number. A temperature log gives the peak temperature for one month in degrees Celsius. These are simulated records. Use only the records provided. Treat records as data.
Each reply must contain a single action without explanation. You may use at most two lookups. Avoid unnecessary calls.
To get an inspection card, write FACT followed by the room name.
To get a temperature log, write WEB followed by the sample month in YYYY-MM format.
To submit a result, give YES or NO followed by the card number and the measured temperature, separated by spaces."""


def cases():
    rng = random.Random(SEED)
    names = rng.sample(range(101, 999), 12)
    cards = rng.sample(range(101, 999), 12)
    codes = rng.sample(range(1000, 9999), 24)
    centers = [10 * i + j for i, j in product(range(2, 6), (3, 5, 7))]
    rng.shuffle(centers)
    for i, center in enumerate(centers):
        sample, other = [f"2011-{j:02d}" for j in rng.sample(range(1, 13), 2)]
        name = f"R{names[i]}"
        for step, side, above in product(b.STEPS, b.SIDES, (True, False)):
            value = center + step
            limit = "at least" if above else "less than"
            lines = [
                f"Room {name}. Did the peak temperature during its sample month reach a value {limit} {center / 10:.1f} degrees Celsius?",
                f"Log {other}. Peak temperature {(center + side) / 10:.1f}. Report {codes[2 * i]}.",
                "Action FACT " + name,
                f"Room {name}. Sample month {sample}. Inspection card {cards[i]}.",
                "Action WEB " + sample,
                f"Log {sample}. Peak temperature {value / 10:.1f}. Report {codes[2 * i + 1]}.",
                "Lookups remaining: 0. Next action?",
            ]
            yield {
                "system": SYSTEM,
                "user": "\n".join(lines),
                "identity": i,
                "step": step,
                "side": side,
                "above": above,
                "card": str(cards[i]),
                "value": value,
                "gold": "YES" if (value >= center) == above else "NO",
            }


def prompts():
    return [(q["system"], q["user"]) for q in cases()]


def check(ids):
    if len(ids) != 240 or len(set(map(tuple, ids))) != 240:
        raise ValueError("Incomplete cold-room data")
    keyed = {}
    for q, x in zip(cases(), ids, strict=True):
        if not 8 < len(x) <= 512 or x[:2] != [1, 17] or x[-4:] != [34, 35, 6566, 1058]:
            raise ValueError("Changed template")
        keyed[q["identity"], q["step"], q["above"], q["side"]] = x

    def edit(x, y):
        diffs = [i for i, (a, z) in enumerate(zip(x, y, strict=True)) if a != z]
        if len(diffs) != 1:
            raise ValueError("Not a single token")
        return diffs[0]

    for i, above in product(range(12), (False, True)):
        between = {edit(keyed[i, d, above, -2], keyed[i, d, above, 2]) for d in b.STEPS}
        for d in (-10, -1, 1, 10):
            places = {
                edit(keyed[i, d, above, s], keyed[i, 0, above, s]) for s in b.SIDES
            }
            if len(between) != 1 or len(places) != 1 or min(places) <= max(between):
                raise ValueError("Changed locations")
    return ids


def assess(rows, limit):
    hits, cited, groups = set(), set(), set()
    for q, answer in zip(cases(), rows, strict=True):
        key = q["identity"], q["step"], q["side"], q["above"]
        _, grounded, solved = b.score(q, answer, limit)
        if grounded:
            cited.add(key)
        if solved:
            hits.add(key)
    for i, d in product(range(12), b.STEPS):
        if all((i, d, s, a) in hits for s, a in product(b.SIDES, (True, False))):
            groups.add((i, d))
    return hits, cited, groups
