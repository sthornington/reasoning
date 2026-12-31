"""Paired relevance checks for card, measurement and finished evidence states."""

import random
from functools import cache
from pathlib import Path

import dense_finish_context as context
import dense_turn_cases as base
from binding_portable import checksum
from skills_probe import digest
from width_study import read

ROOT = base.ROOT / "relevance"
READY = ROOT / "inputs.json"
WORDS = base.source.cases.WORDS
FACT, WEB, YES, NO = ("FACT", "WEB", "YES", "NO")
SEED = 801924
NAMES = [
    "Paper",
    "Food",
    "Music",
    "Book",
    "Plant",
    "Bird",
    "Cat",
    "Dog",
    "House",
    "Door",
    "Table",
    "Wall",
    "Window",
    "Ship",
    "Road",
    "Train",
    "Town",
    "Floor",
    "Bank",
    "Fish",
    "Game",
    "Ring",
    "King",
    "Mouse",
]
HALF = 384
N = 2 * HALF
STEPS = (
    "neither",
    "observation",
    "card",
    "both",
    "got-card",
    "got-last-card",
    "got-last-web",
    "got-both",
)
CARD = (False, False, True, True, True, True, True, True)
OBS = (False, True, False, True, False, True, True, True)


def panel():
    excluded = (
        set(base.source.NAMES)
        | set(base.source.cases.NAMES)
        | set(base.source.e.task.TOPICS)
        | {q["name"] for m in context.panels() for q in m.panel()}
    )
    if len(set(NAMES)) != 24 or set(NAMES) & excluded:
        raise ValueError("Catalog overlap")
    rng = random.Random(SEED)
    numbers = rng.sample(range(100, 1000), 96)
    years = rng.sample(range(1998, 2022), 24)
    for i, name in enumerate(NAMES):
        roster = NAMES[i // 12 * 12 : (i // 12 + 1) * 12]
        first, second, decoy = rng.sample([x for x in roster if x != name], 3)
        month, other = rng.sample(range(1, 10), 2)
        year = years[i]
        date = f"{year}-0{month}"
        wrong = f"{year}-0{other}"
        threshold = rng.randrange(62, 78)
        measured = threshold + (-1 if i % 2 else 1)
        code, returned, a, b = numbers[4 * i : 4 * i + 4]

        def card(who, when, number):
            return f"{who} exhibit. Sample month {when}. Catalog card {number}."

        def observation(when, event, value=measured):
            return f"USGS {when}. Maximum magnitude {value / 10:.1f}. Event ex{event}."

        distractors = [card(first, f"{year}-10", a), card(second, f"{year}-11", b)]
        for changed in (False, True):
            for above in (True, False):
                op = "at least" if above else "less than"
                topic = (
                    f"For the sample month of exhibit {name}, was the largest global earthquake magnitude {op} {threshold / 10:.1f}?"
                    if changed
                    else f"Exhibit {name}. Is the largest global earthquake magnitude in its sample month {op} {threshold / 10:.1f}?"
                )
                answer = YES if (measured > threshold) == above else NO
                for j, step in enumerate(STEPS):
                    # First four states form a 2x2. Others extend those same
                    # histories with exactly the result of the missing lookup.
                    start = (0, 1, 2, 3, 0, 1, 2, 0)[j]
                    lines = [topic, *distractors]
                    if changed or CARD[start]:
                        lines.append(card(name if CARD[start] else decoy, date, code))
                    if changed or OBS[start]:
                        lines.append(observation(date if OBS[start] else wrong, a))
                    calls = []
                    if j in (4, 5, 7):
                        calls.append(
                            (
                                f"Action FACT {name}",
                                card(name, date, returned if changed else code),
                            )
                        )
                    if j in (6, 7):
                        calls.append(
                            (
                                f"Action WEB {date}",
                                observation(date, b if changed else a),
                            )
                        )
                    for pair in calls:
                        lines.extend(pair)
                    lines.append(f"Lookups remaining: {2 - len(calls)}. Next action?")
                    gold = FACT if not CARD[j] else WEB if not OBS[j] else answer
                    yield {
                        "system": base.source.e.SYSTEM,
                        "user": "\n".join(lines),
                        "gold": gold,
                        "step": step,
                        "index": i,
                        "contrast": changed,
                        "above": above,
                    }


def config():
    return {
        "code": checksum(Path(__file__)),
        "inputs": read(base.source.INPUTS)["digest"],
        "tokenizer": checksum(Path(base.transfer.__file__)),
        "examples": digest(list(panel())),
    }


def changed(a, b):
    if len(a) != len(b):
        raise ValueError("Changed positions")
    different = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    if len(different) != 1:
        raise ValueError("Expected one token")
    return different[0]


def validate(data):
    if len(data) != N or len({tuple(q) for q, _ in data}) != N:
        raise ValueError("Wrong history count")
    for i, ((seq, label), q) in enumerate(zip(data, panel(), strict=True)):
        if (
            seq[:2] != [1, 17]
            or seq[-4:] != [34, 35, 6566, 1058]
            or not 8 < len(seq) <= 512
            or any(type(t) is not int or t < 0 or t >= 131072 for t in seq)
            or label != WORDS[q["gold"]][0]
            or i // 32 != q["index"]
        ):
            raise ValueError("Invalid lookup history")
        if i % 8 == 0 and q["contrast"]:
            a, b, c, d = [s for s, _ in data[i : i + 4]]
            name, date = changed(a, c), changed(a, b)
            if name == date or changed(b, d) != name or changed(c, d) != date:
                raise ValueError("Unmatched interventions")
    return data


def checked(file=READY):
    return validate(base.req.c.load(file, config()))


@cache
def tokenizer_path():
    live = base.source.cases.trial.s.c.d.prior.live
    return live.LAB / live.STUDENTS["core"] / "model"


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    data = []
    for q in panel():
        tokens, target = base.transfer.encode(tok, q)
        if target != [*WORDS[q["gold"]], tok.eos_token_id]:
            raise ValueError("Unexpected command")
        data.append([tokens, target[0]])
    validate(data)
    ROOT.mkdir(exist_ok=True, parents=True)
    base.req.c.save(READY, config(), data, checked)
    print("Checked", len(data), "independent action histories", flush=True)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
