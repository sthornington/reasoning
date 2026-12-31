"""Test whole and fractional digits that point to opposite verdicts."""

import random
from itertools import product
from pathlib import Path

import dense_boundary_cases as boundary
import dense_month_cases as month
from binding_portable import checksum
from skills_probe import digest

n, score = boundary.n, boundary.score
ROOT = n.ROOT / "place"
READY = ROOT / "inputs.json"
NAMES = ("Diopside", "Rutile", "Alunite", "Galena", "Anatase", "Siderite")
SEED = 1936427
STEPS = (-12, -8, -2, 2, 8, 12)
CONFLICT = frozenset((-8, 8))
SIDES = (-3, 3)
COUNT = 144


def cases():
    if len(set(NAMES)) != 6 or set(NAMES) & (month.prior() | set(month.NAMES)):
        raise ValueError("Repeated exhibit")
    rng = random.Random(SEED)
    names = rng.sample(NAMES, 6)
    months = rng.sample([f"2014-{i:02}" for i in range(1, 13)], 12)
    cards = rng.sample(range(111, 999), 6)
    centers = [64, 65, 66, 74, 75, 76]
    rng.shuffle(centers)
    for j, name in enumerate(names):
        sample, extra = months[j], months[j + 6]
        center = centers[j]
        for step, side, above in product(STEPS, SIDES, (True, False)):
            value = center + step
            other = center + side
            op = "at least" if above else "less than"
            lines = [
                f"Exhibit {name}. Is the largest global earthquake magnitude in its sample month {op} {center / 10:.1f}?",
                f"USGS {extra}. Maximum magnitude {other / 10:.1f}. Event mock{j:02}.",
                "Action FACT " + name,
                f"{name} exhibit. Sample month {sample}. Catalog card {cards[j]}.",
                "Action WEB " + sample,
                f"USGS {sample}. Maximum magnitude {value / 10:.1f}. Event test{j:02}.",
                "Lookups remaining: 0. Next action?",
            ]
            yield {
                "system": n.d.e.SYSTEM
                + " All exhibit records and observations in this exercise are simulated.",
                "user": "\n".join(lines),
                "gold": "YES" if (value >= center) == above else "NO",
                "identity": j,
                "step": step,
                "side": side,
                "above": above,
                "card": str(cards[j]),
                "threshold": center,
                "value": value,
                "other": other,
            }


def cfg():
    return {
        "driver": checksum(Path(__file__)),
        "scoring": checksum(Path(boundary.__file__)),
        "template": checksum(Path(n.m.cases.work.s.lessons.n.transfer.__file__)),
        "cases": digest(list(cases())),
        "prior": n.read(n.INPUTS)["digest"],
    }


def key(q):
    return q["identity"], q["step"], q["side"], q["above"]


def validate(data):
    if len(data) != COUNT or len({tuple(p) for p, _ in data}) != COUNT:
        raise ValueError("Wrong panel")
    tokens = {}
    for q, (prompt, label) in zip(cases(), data, strict=True):
        if (
            label != (n.YES if q["gold"] == "YES" else n.NO)
            or prompt[:2] != [1, 17]
            or prompt[-4:] != [34, 35, 6566, 1058]
            or not 8 < len(prompt) <= 512
            or any(type(k) is not int or not 0 <= k < 131072 for k in prompt)
        ):
            raise ValueError("Wrong template or verdict")
        tokens[key(q)] = prompt

    def edited(a, b):
        diff = [j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        if len(diff) != 1:
            raise ValueError("Expected one changed token")
        return diff[0]

    for i, above in product(range(6), (True, False)):
        part = {(d, s): tokens[i, d, s, above] for d, s in product(STEPS, SIDES)}
        other = {edited(part[d, SIDES[0]], part[d, SIDES[1]]) for d in STEPS}
        whole = {
            edited(part[d, s], part[d + offset, s])
            for d, offset, s in product((-2, 2), (-10, 10), SIDES)
        }
        tenth = {
            edited(part[d - 2, s], part[d + 2, s])
            for d, s in product((-10, 0, 10), SIDES)
        }
        if not (
            len(other) == len(whole) == len(tenth) == 1
            and min(other) < min(whole) < min(tenth)
        ):
            raise ValueError("Unexpected place value or unrelated change")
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
    print("Verified place value histories", len(rows), flush=True)


def assess(rows, limit):
    if len(rows) != COUNT:
        raise ValueError("Incomplete action set")
    solved, grounded, verdicts = set(), set(), {}
    for q, answer in zip(cases(), rows, strict=True):
        verdict, cited, correct = score(q, answer, limit)
        if verdict:
            verdicts[key(q)] = verdict
        if cited:
            grounded.add(key(q))
        if correct:
            solved.add(key(q))
    groups, sensitive, answered = set(), set(), set()
    for i, d in product(range(6), STEPS):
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
        "sweeps": {
            (i, s, a)
            for i, s, a in product(range(6), SIDES, (True, False))
            if all((i, d, s, a) in solved for d in STEPS)
        },
    }


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
