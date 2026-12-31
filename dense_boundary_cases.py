"""Controlled supplied histories, including ties and unrelated observations."""

import random
from decimal import Decimal
from itertools import product
from pathlib import Path

import dense_card_numbers as n
from binding_portable import checksum
from skills_probe import digest

ROOT = n.ROOT / "boundary"
READY = ROOT / "inputs.json"
NAMES = (
    "Coral",
    "Pearl",
    "Amber",
    "Ruby",
    "Jet",
    "Sable",
    "Opal",
    "Jade",
    "Onyx",
    "Glass",
    "Slate",
    "Marble",
)
SEED = 1369811
STEPS = (-10, -1, 0, 1, 10)
SIDES = (-2, 2)
COUNT = 240


def cases():
    g = n.u.t.v.t.search.c.g
    prior = (
        set(n.NAMES) | set(n.d.NAMES) | set(n.m.cases.NAMES) | set(n.d.e.task.TOPICS)
    )
    for book in (g.book, g.t.task.book, n.u.t.v.t.search.season.b.load()):
        prior.update(book.TOPICS)
    if len(set(NAMES)) != 12 or prior.intersection(NAMES):
        raise ValueError("Repeated exhibit")
    rng = random.Random(SEED)
    names = list(NAMES)
    rng.shuffle(names)
    months = [f"2015-{j:02}" for j in range(1, 13)]
    rng.shuffle(months)
    cards = rng.sample(range(111, 999), 12)
    centers = [10 * a + b for a, b in product((6, 7), range(2, 8))]
    rng.shuffle(centers)
    for j, name in enumerate(names):
        month, extra = months[j], months[(j + 5) % 12]
        center = centers[j]
        for step, side, above in product(STEPS, SIDES, (True, False)):
            op = "at least" if above else "less than"
            lines = [
                f"Exhibit {name}. Is the largest global earthquake magnitude in its sample month {op} {center / 10:.1f}?",
                f"USGS {extra}. Maximum magnitude {(center + side) / 10:.1f}. Event mock{j:02}.",
                "Action FACT " + name,
                f"{name} exhibit. Sample month {month}. Catalog card {cards[j]}.",
                "Action WEB " + month,
                f"USGS {month}. Maximum magnitude {(center + step) / 10:.1f}. Event test{j:02}.",
                "Lookups remaining: 0. Next action?",
            ]
            yield {
                "system": n.d.e.SYSTEM
                + " All exhibit records and observations in this exercise are simulated.",
                "user": "\n".join(lines),
                "gold": "YES" if (step >= 0) == above else "NO",
                "identity": j,
                "step": step,
                "side": side,
                "above": above,
                "card": str(cards[j]),
                "value": center + step,
            }


def cfg():
    return {
        "driver": checksum(Path(__file__)),
        "template": checksum(Path(n.m.cases.work.s.lessons.n.transfer.__file__)),
        "cases": digest(list(cases())),
        "prior": n.read(n.INPUTS)["digest"],
    }


def validate(data):
    samples = list(cases())
    if (
        len(data) != COUNT
        or len(samples) != COUNT
        or len({tuple(p) for p, _ in data}) != COUNT
    ):
        raise ValueError("Wrong panel")
    tokens = {}
    for q, (prompt, label) in zip(samples, data, strict=True):
        if (
            label != (n.YES if q["gold"] == "YES" else n.NO)
            or prompt[:2] != [1, 17]
            or prompt[-4:] != [34, 35, 6566, 1058]
            or not 8 < len(prompt) <= 512
            or any(type(k) is not int or not 0 <= k < 131072 for k in prompt)
        ):
            raise ValueError("Wrong template or verdict")
        tokens[q["identity"], q["step"], q["side"], q["above"]] = prompt

    def edited(a, b):
        diff = [j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        if len(diff) != 1:
            raise ValueError("Expected one changed token")
        return diff[0]

    for i, above in product(range(12), (True, False)):
        distractors = {
            edited(tokens[i, d, -2, above], tokens[i, d, 2, above]) for d in STEPS
        }
        if len(distractors) != 1:
            raise ValueError("Inconsistent distractor")
        indices = {}
        for step in (-10, -1, 1, 10):
            locations = {
                edited(tokens[i, step, s, above], tokens[i, 0, s, above]) for s in SIDES
            }
            if len(locations) != 1 or min(locations) <= min(distractors):
                raise ValueError("Wrong observation edited")
            indices[step] = min(locations)
        if not (indices[-10] == indices[10] < indices[-1] == indices[1]):
            raise ValueError("Wrong place value")
    return data


def checked(path=READY):
    return validate(n.c.load(path, cfg()))


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    live = n.m.cases.trial.s.c.d.prior.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    encode = n.m.cases.work.s.lessons.n.transfer.encode
    if [encode(tok, q)[0] for q in n.examples()] != [p for p, _ in n.inputs()]:
        raise ValueError("Changed tokenizer")
    rows = []
    for q in cases():
        prompt, target = encode(tok, q)
        if target != [*n.m.cases.WORDS[q["gold"]], tok.eos_token_id]:
            raise ValueError("Changed answer")
        rows.append([prompt, target[0]])
    ROOT.mkdir(parents=True, exist_ok=True)
    n.c.save(READY, cfg(), rows, checked)
    print("Verified matched histories", len(rows), flush=True)


def score(q, answer, limit):
    text, length, done = answer
    if (
        type(length) is not int
        or not 0 <= length <= limit
        or type(done) is not bool
        or not isinstance(text, str)
    ):
        raise ValueError("Invalid action")
    kind, content = n.d.e.task.action(text, done)
    if kind != "answer":
        return None, False, False
    verdict, card, value = content.split()
    cited = card == q["card"] and Decimal(value) == Decimal(q["value"]) / 10
    return verdict, cited, cited and verdict == q["gold"]


def assess(rows, limit):
    if len(rows) != COUNT:
        raise ValueError("Incomplete action set")
    solved = set()
    grounded = set()
    verdicts = {}
    for q, answer in zip(cases(), rows, strict=True):
        key = (q["identity"], q["step"], q["side"], q["above"])
        verdict, cited, correct = score(q, answer, limit)
        if verdict:
            verdicts[key] = verdict
        if cited:
            grounded.add(key)
        if correct:
            solved.add(key)
    groups = set()
    sensitive = set()
    answered = set()
    for i, d in product(range(12), STEPS):
        if all((i, d, s, a) in solved for s, a in product(SIDES, (True, False))):
            groups.add((i, d))
        for a in (True, False):
            x, y = (verdicts.get((i, d, s, a)) for s in SIDES)
            if x and y:
                answered.add((i, d, a))
                if x != y:
                    sensitive.add((i, d, a))
    return {
        "solved": solved,
        "grounded": grounded,
        "groups": groups,
        "flips": sensitive,
        "answered": answered,
    }


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
