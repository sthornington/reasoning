"""One- to three-token arguments with unseen subjects and a new measurement domain."""

import random
from collections import Counter
from functools import cache
from itertools import product
from pathlib import Path

import dense_three_compare_repeat as r
import dense_three_compare_tools as tools
from binding_portable import checksum
from skills_probe import digest

t, e, refit = r.t, r.e, r.edit
c, j = t.c, t.j
SCRIPT = Path(__file__)
ROOT = r.ROOT / "span"
READY = ROOT / "queries.json"
SEED = 762083
TRAIN = 24
HELD = 12
PER = 40
N = TRAIN * PER
EXAM = HELD * PER
# Initial requested card, observation type, retrieval history.
STATES = (
    (False, 0, ""),
    (False, -1, ""),
    (False, 1, ""),
    (True, 0, ""),
    (True, -1, ""),
    (True, 1, ""),
    (False, -1, "F"),
    (False, 1, "F"),
    (True, -1, "W"),
    (False, 0, "FW"),
)
ROOTS = [
    "Stone",
    "Cedar",
    "Rain",
    "Quartz",
    "Alder",
    "Fern",
    "Wind",
    "Dune",
    "Field",
    "Birch",
    "Bell",
    "Bear",
    "Brook",
    "Gold",
    "Slate",
    "Night",
    "Ash",
    "Steel",
    "Raven",
    "Owl",
    "Frog",
    "Mint",
    "Clay",
    "Chalk",
    "Silver",
    "Brick",
    "Meadow",
    "Bay",
    "Elm",
    "Torch",
    "Tide",
    "Wolf",
    "Peak",
    "Amber",
    "Pine",
    "Maple",
    "Wood",
    "Creek",
    "Pearl",
    "Bread",
    "Blue",
    "Red",
    "Gray",
    "Sea",
    "River",
    "White",
    "Ice",
    "Black",
    "Summer",
    "Winter",
    "Spring",
    "Star",
    "Sun",
    "Moon",
    "Storm",
    "Hill",
    "Lake",
    "Green",
    "Rock",
    "Light",
    "Sand",
    "Water",
    "Lime",
    "Snow",
    "Salt",
    "Ocean",
    "Glass",
    "North",
    "South",
    "East",
    "West",
    "Earth",
    "Cloud",
    "Fire",
    "Metal",
    "Sky",
    "Coast",
    "High",
    "Deep",
    "Shell",
    "Oak",
    "Garden",
    "Tower",
    "Rose",
    "Silver",
    "Round",
    "Heart",
]
ENDINGS = [
    "ridge",
    "chester",
    "haven",
    "vale",
    "field",
    "crest",
    "harbor",
    "brook",
    "wood",
    "ford",
    "dale",
    "bury",
    "ley",
    "point",
    "springs",
    "cove",
    "worth",
    "port",
    "grove",
    "hill",
    "bridge",
    "moor",
    "stone",
    "fall",
    "well",
]


def forbidden():
    return set(c.s.NAMES) | {
        q["name"] for _, bench in tools.old.s.PANELS for q in bench.panel()
    }


def subjects(tok):
    rng = random.Random(SEED)
    candidates = sorted(
        {a + b for a, b in product(ROOTS, ["", *ENDINGS])} - forbidden()
    )
    rng.shuffle(candidates)
    sets = [[] for _ in range(3)]
    for name in candidates:
        enc = tok.encode(" " + name, add_special_tokens=False)
        k = len(enc)
        if not 1 <= k <= 3 or len(sets[k - 1]) >= 12:
            continue
        if (
            tok.encode(" FACT " + name, add_special_tokens=False)
            != c.s.WORDS[c.s.FACT] + enc
        ):
            continue
        sets[k - 1].append(name)
        if list(map(len, sets)) == [12] * 3:
            break
    if list(map(len, sets)) != [12] * 3:
        raise ValueError("Not enough distinct names")
    return [v for group in zip(*sets, strict=True) for v in group]


def examples(names):
    if len(names) != 36 or len(set(names)) != 36 or set(names) & forbidden():
        raise ValueError("Expected independent subjects")
    rng = random.Random(SEED + 1)
    ids = rng.sample(range(100, 1000), 36)
    dates = rng.sample(
        [f"{y}-{m:02d}" for y in range(1992, 2026) for m in range(1, 13)], 36
    )
    measured = rng.sample(list(range(51, 89)), 36)
    events = ["ev" + str(x) for x in rng.sample(range(1000000, 9999999), 36)]
    for domain in (0, 1):
        system = c.s.base.source.e.SYSTEM
        if domain:
            system = (
                system.replace("exhibit", "station")
                .replace("USGS", "weather")
                .replace("largest global earthquake magnitude", "peak daily rainfall")
            )

        def card(i, domain=domain):
            noun = "station" if domain else "exhibit"
            return f"{names[i]} {noun}. Sample month {dates[i]}. Catalog card {ids[i]}."

        def observation(i, domain=domain):
            service = "Weather" if domain else "USGS"
            field = "Peak rainfall" if domain else "Maximum magnitude"
            return f"{service} {dates[i]}. {field} {measured[i] / 10:.1f}. Event {events[i]}."

        for i in range(TRAIN if domain else 0, 36):
            start, stop = (0, 24) if i < TRAIN else (24, 36)
            decoys = [start + (i - start + k) % (stop - start) for k in (5, 7, 11)]
            name = names[i]
            gap = 1 if i < TRAIN else 2
            for above, side in product((True, False), (-1, 1)):
                op = "at least" if above else "less than"
                limit = measured[i] - gap * side
                if domain:
                    question = f"At station {name}, was peak daily rainfall in the assigned month {op} {limit / 10:.1f}?"
                elif i % 2:
                    question = f"For the sample month of exhibit {name}, was the largest global earthquake magnitude {op} {limit / 10:.1f}?"
                else:
                    question = f"Exhibit {name}. Is the largest global earthquake magnitude in its sample month {op} {limit / 10:.1f}?"
                for state, (present, seen, calls) in enumerate(STATES):
                    has = present or "F" in calls
                    valid = seen == 1 or "W" in calls
                    lines = [question]
                    roster = decoys[:2]
                    if present:
                        roster.insert((i // 3) % 3, i)
                    elif (i // 3) % 2:
                        roster.insert((i // 3) % 3, decoys[2])
                    lines.extend(card(k) for k in roster)
                    if seen:
                        lines.append(observation(i if seen == 1 else decoys[2]))
                    if "F" in calls:
                        lines.extend(["Action FACT " + name, card(i)])
                    if "W" in calls:
                        lines.extend(["Action WEB " + dates[i], observation(i)])
                    lines.append(f"Lookups remaining: {2 - len(calls)}. Next action?")
                    if not has:
                        gold = "FACT " + name
                    elif not valid:
                        gold = "WEB " + dates[i]
                    else:
                        verdict = "YES" if (measured[i] >= limit) == above else "NO"
                        gold = f"{verdict} {ids[i]} {measured[i] / 10:.1f}"
                    yield {
                        "system": system,
                        "user": "\n".join(lines),
                        "gold": gold,
                        "index": i,
                        "state": state,
                        "domain": domain,
                        "above": above,
                    }


@cache
def config():
    return {
        "driver": checksum(SCRIPT),
        "source": checksum(Path(c.s.base.source.e.__file__)),
        "tokenizer": checksum(c.s.tokenizer_path() / "tokenizer.json"),
        "excluded": digest(sorted(forbidden())),
        "seed": SEED,
    }


def validate(doc):
    rows = doc["data"]
    if len(rows) != N + 2 * EXAM or len(set(map(tuple, (x for x, y in rows)))) != len(
        rows
    ):
        raise ValueError("Repeated or missing cases")
    for k, ((x, y), q) in enumerate(zip(rows, examples(doc["names"]), strict=True)):
        tag = q["gold"].split()[0]
        idx = q["index"]
        n = {"FACT": 4 + idx % 3, "WEB": 11, "YES": 10, "NO": 10}[tag]
        if (
            len(y) != n
            or y[-1] != 2
            or 2 in y[:-1]
            or y[: len(c.s.WORDS[tag])] != c.s.WORDS[tag]
            or len(x) + len(y) >= 488
            or x[:2] != [1, 17]
            or not all(0 <= a < 131072 for a in x + y)
            or (k < N) != (idx < TRAIN)
            or k % 10 != q["state"]
            or q["domain"] != int(k >= N + EXAM)
        ):
            raise ValueError("Wrong source or token widths")
        if (
            tag == "FACT"
            and sum(x[j : j + len(y) - 3] == y[2:-1] for j in range(len(x))) != 1
        ):
            raise ValueError("Name not uniquely present")
        if (k // 10) % 2:
            before, prev = rows[k - 10]
            differences = [
                i for i, (a, b) in enumerate(zip(before, x, strict=True)) if a != b
            ]
            if not 1 <= len(differences) <= 2 or any(
                not all(t.f.p.DIGIT <= a < t.f.p.DIGIT + 10 for a in (x[i], before[i]))
                for i in differences
            ):
                raise ValueError("Not a threshold pair")
            if (prev == y) != (tag in ("FACT", "WEB")) or prev[1:] != y[1:]:
                raise ValueError("Changed target details")
    return doc


def checked(file=READY):
    return validate(j.c.load(file, config()))


def train(doc):
    # Use all opening states and one complete continuation per action, subject and direction.
    terms = []
    for i, (seq, y) in enumerate(doc["data"][:N]):
        if (i // 10) % 2 == 0 and i % 10 in (0, 3, 5):
            terms.extend((i, k, seq + y[:k]) for k in range(1, len(y)))
    if len(terms) != 1104:
        raise ValueError("Missing command fields")
    return terms


def prepare():
    if READY.is_file():
        return checked()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        c.s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    names = subjects(tok)
    rows = []
    for q in examples(names):
        x, y = c.s.base.transfer.encode(tok, q)
        if tok.decode(y[:-1]).strip() != q["gold"]:
            raise ValueError("Token target changed")
        rows.append([x, y])
    doc = validate({"names": names, "data": rows})
    train(doc)
    print("New cases", len(rows), Counter(len(y) for _, y in rows), flush=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    j.c.save(READY, config(), doc, checked)


def job():
    from campaign import Work

    return Work(
        "span-cases",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--span-cases"),
        (refit.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
