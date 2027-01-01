"""Matched date and variable-length requests disjoint by stem, name and prompt."""

import random
import sys
from functools import cache
from itertools import product
from pathlib import Path

import dense_three_action_cross as cross
import dense_three_binding_cases as binding
import dense_three_span_teacher as reference
import dense_three_topic as topics
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = cross.ROOT / "requests"
READY, REF = ROOT / "prompts.json", ROOT / "teacher.json"
SEED = 714184
TRAIN, TEST = 24, 12
FACT, WEB = "catalog", "date"
d, t = binding.d, cross.t
# Choose single-token stems, each with two successively longer names.
STEMS = [
    "Air",
    "Angel",
    "Apple",
    "Art",
    "Bank",
    "Bay",
    "Beach",
    "Bell",
    "Bird",
    "Black",
    "Blue",
    "Board",
    "Book",
    "Branch",
    "Bread",
    "Brick",
    "Bridge",
    "Bright",
    "Brown",
    "Camp",
    "Castle",
    "Chest",
    "Church",
    "Circle",
    "City",
    "Clear",
    "Cloud",
    "Club",
    "Cold",
    "Copper",
    "Creek",
    "Cross",
    "Crown",
    "Dance",
    "Dark",
    "Day",
    "Deep",
    "Doctor",
    "Dog",
    "Dream",
    "Early",
    "East",
    "Fair",
    "Fall",
    "Farm",
    "Field",
    "Fire",
    "Fish",
    "Flat",
    "Flower",
    "Force",
    "Forest",
    "Four",
    "Garden",
    "Gate",
    "Glass",
    "Gold",
    "Golden",
    "Grand",
    "Grass",
    "Gray",
    "Green",
    "Grey",
    "Ground",
    "Half",
    "Hand",
    "Hard",
    "High",
    "Hill",
    "Home",
    "Hope",
    "Horn",
    "Horse",
    "House",
    "Ice",
    "Iron",
    "King",
    "Lake",
    "Land",
    "Leaf",
    "Life",
    "Light",
    "Line",
    "Long",
    "Low",
    "Magic",
    "Main",
    "Market",
    "Metal",
    "Middle",
    "Mill",
    "Moon",
    "Music",
    "New",
    "Night",
    "North",
    "Oak",
    "Ocean",
    "Old",
    "Open",
    "Paper",
    "Park",
    "Path",
    "Peace",
    "Pearl",
    "Phone",
    "Pine",
    "Pink",
    "Plain",
    "Plan",
    "Plant",
    "Point",
    "Pool",
    "Port",
    "Press",
    "Rain",
    "Red",
    "Rice",
    "Ridge",
    "River",
    "Road",
    "Rock",
    "Root",
    "Rough",
    "Round",
    "Row",
    "Sand",
    "School",
    "Sea",
    "Shadow",
    "Sharp",
    "Shell",
    "Shop",
    "Short",
    "Side",
    "Silver",
    "Sky",
    "Small",
    "Smith",
    "Snow",
    "Soft",
    "Sound",
    "South",
    "Space",
    "Spring",
    "Square",
    "Star",
    "Station",
    "Stone",
    "Storm",
    "Story",
    "Stream",
    "Street",
    "Strong",
    "Sun",
    "Sweet",
    "Table",
    "Tea",
    "Top",
    "Town",
    "Trail",
    "Train",
    "Tree",
    "Union",
    "Wall",
    "Watch",
    "Water",
    "Wave",
    "Well",
    "West",
    "White",
    "Wide",
    "Wind",
    "Winter",
    "Wolf",
    "Wood",
    "World",
    "Yard",
]
SUFFIXES = [
    "bank",
    "bay",
    "berry",
    "bridge",
    "brook",
    "burn",
    "bury",
    "cliff",
    "craft",
    "crest",
    "dale",
    "end",
    "fall",
    "field",
    "ford",
    "gate",
    "grove",
    "hall",
    "haven",
    "head",
    "hill",
    "house",
    "lake",
    "land",
    "leaf",
    "line",
    "mark",
    "mere",
    "mill",
    "park",
    "point",
    "port",
    "ridge",
    "rise",
    "river",
    "rock",
    "rose",
    "shore",
    "side",
    "spring",
    "star",
    "stone",
    "storm",
    "town",
    "tree",
    "vale",
    "view",
    "wall",
    "ward",
    "water",
    "way",
    "well",
    "wood",
    "works",
]


def excluded():
    return (
        binding.excluded()
        | set(binding.checked()["names"])
        | set(topics.checked()["novel"])
    )


def names(tok, exclude):
    rng = random.Random(SEED)
    roots = sorted(set(STEMS) - exclude)
    rng.shuffle(roots)

    def tokens(s):
        return tok.encode(" " + s, add_special_tokens=False)

    def usable(s, expected):
        return (
            s not in exclude
            and tokens(s) == expected
            and tok.encode(" FACT " + s, add_special_tokens=False)
            == [19267, 4061, *expected]
        )

    suffix = sorted(set(SUFFIXES))
    result = []
    for root in roots:
        first = tokens(root)
        if len(first) != 1 or not usable(root, first):
            continue
        rng.shuffle(suffix)
        for a, b in product(suffix, suffix):
            if a == b:
                continue
            second = first + tok.encode(a, add_special_tokens=False)
            third = second + tok.encode(b, add_special_tokens=False)
            if (
                len(second) == 2
                and len(third) == 3
                and usable(root + a, second)
                and usable(root + a + b, third)
            ):
                result.append([root, root + a, root + a + b])
                break
        if len(result) == TRAIN + TEST:
            return result
    raise ValueError("Insufficient disjoint name families")


def questions(names, held):
    if len(names) != TRAIN + TEST:
        raise ValueError("Incomplete family split")
    rng = random.Random(SEED + 1 + int(held))
    pool = names[TRAIN:] if held else names[:TRAIN]
    prompts = []
    for start, turn, style in product(range(0, len(pool), 3), range(3), range(2)):
        members = pool[start : start + 3]
        roster = members[turn:] + members[:turn]
        year = rng.randrange(1996, 2025)
        dates = [f"{year}-{m:02d}" for m in rng.sample(range(1, 13), 3)]
        cards = rng.sample(range(100, 1000), 3)
        decoys = [pool[(start + 3 + i) % len(pool)][1] for i in range(3)]
        threshold = f"{6 + turn / 2 + 0.1 * style:.1f}"
        op = "less than" if style else "at least"
        for kind, width, idx in product((WEB, FACT), range(3), range(3)):
            name = roster[idx][width]
            occupants = [r[width] for r in roster] if kind == WEB else decoys
            lines = [
                f"{q} exhibit. Sample month {s}. Catalog card {c}."
                for q, s, c in zip(occupants, dates, cards, strict=True)
            ]
            if style:
                ask = f"In the sample month of the {name} exhibit, was the largest global earthquake magnitude {op} {threshold}?"
            else:
                ask = f"Consider the {name} exhibit. Was the largest global earthquake magnitude in its sample month {op} {threshold}?"
            prompts.append(
                {
                    "system": d.c.s.base.source.e.SYSTEM,
                    "user": "\n".join(
                        [ask, *lines, "Lookups remaining: 2. Next action?"]
                    ),
                    "gold": "WEB " + dates[idx] if kind == WEB else "FACT " + name,
                    "kind": kind,
                    "index": idx,
                    "width": width + 1,
                    "subject": (start + (turn + idx) % 3),
                    "dates": dates,
                }
            )
    return prompts


def config():
    return {
        "script": checksum(SCRIPT),
        "excluded": digest(sorted(excluded())),
        "tokenizer": checksum(d.c.s.tokenizer_path() / "tokenizer.json"),
        "seed": SEED,
    }


def verify(doc):
    names = doc["names"]
    flat = [n for group in names for n in group]
    if (
        len(set(flat)) != 3 * (TRAIN + TEST)
        or set(flat) & excluded()
        or any(
            len(g) != 3 or not g[2].startswith(g[1]) or not g[1].startswith(g[0])
            for g in names
        )
    ):
        raise ValueError("Overlapping subject")
    used = set()
    for held, part in enumerate(("train", "test")):
        qs = questions(names, bool(held))
        rows = doc[part]
        if (
            len(rows) != (TEST if held else TRAIN) * 36
            or digest(qs) != doc[part + "_digest"]
        ):
            raise ValueError("Changed prompt set")
        for q, (seq, out, places) in zip(qs, rows, strict=True):
            if (
                tuple(seq) in used
                or seq[:2] != [1, 17]
                or seq[-2:] != [6566, 1058]
                or len(seq) >= 465
                or len(places) != 3
                or places != sorted(set(places))
                or min(places) < 1
                or max(places) + 7 > len(seq)
                or out[-1] != 2
            ):
                raise ValueError("Invalid prompt, date or response")
            used.add(tuple(seq))
            if q["kind"] == WEB:
                pos = places[q["index"]]
                if out != [1488, 34112, 1032, *seq[pos : pos + 7], 2]:
                    raise ValueError("Mismatched date")
            elif len(out) != 3 + q["width"] or out[:2] != [19267, 4061]:
                raise ValueError("Mismatched name")
        for i in range(0, len(rows), 18):
            for a in (0, 3, 6):
                triplet = rows[i + a : i + a + 3]
                if (
                    len({tuple(p) for _, _, p in triplet}) != 1
                    or len({len(s) for s, _, _ in triplet}) != 1
                    or len({tuple(x) for _, x, _ in triplet}) != 3
                ):
                    raise ValueError("Unmatched month choices")
            for j in range(3):
                short, mid, long = [rows[i + 9 + 3 * k + j] for k in range(3)]
                if (
                    short[1][:-1] != mid[1][:-2]
                    or mid[1][:-1] != long[1][:-2]
                    or len({tuple(x[0][x[2][0] :]) for x in (short, mid, long)}) != 1
                ):
                    raise ValueError("Inconsistent extension")
    return doc


@cache
def checked(file=READY):
    return verify(t.j.c.load(file, config()))


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    from dense_three_action_fields import span

    tok = AutoTokenizer.from_pretrained(
        d.c.s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    doc = {"names": names(tok, excluded())}
    for held, key in enumerate(("train", "test")):
        qs = questions(doc["names"], bool(held))
        doc[key + "_digest"] = digest(qs)
        doc[key] = []
        for q in qs:
            seq, out = d.c.s.base.transfer.encode(tok, q)
            if (
                tok.decode(out[:-1]).strip() != q["gold"]
                or d.c.s.base.transfer.encode(tok, {**q, "gold": "unused"})[0] != seq
            ):
                raise ValueError("Incorrect command encoding")
            positions = [
                span(seq, tok.encode(s, add_special_tokens=False)) for s in q["dates"]
            ]
            doc[key].append([seq, out, positions])
    verify(doc)
    ROOT.mkdir(parents=True, exist_ok=True)
    t.j.c.save(READY, config(), doc, checked)
    print("Sealed requests", len(doc["train"]), len(doc["test"]), flush=True)


@cache
def teacher():
    z = isolated(reference)
    z.N, z.DEST = TEST * 36, REF
    z.exam = lambda: questions(checked()["names"], True)
    cfg = z.config
    z.config = lambda: {
        **cfg(),
        "request": checksum(SCRIPT),
        "panel": read(READY)["digest"],
    }
    fn = z.checked
    z.checked = lambda file=REF: fn(file)
    return z


def job():
    from campaign import Work

    return Work(
        "request-contrasts",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--request-contrasts",
        ),
        (topics.READY, binding.READY),
    )


def teacher_job():
    from campaign import Work

    return Work(
        "request-reference",
        REF,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "reference"),
        (READY, reference.DEST),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["reference"]:
            teacher().run()
        else:
            prepare()
