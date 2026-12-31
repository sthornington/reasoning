"""Independent reports, symmetric offsets and a one-digit change of relevant month."""

import random
from itertools import product
from pathlib import Path

import dense_clutter_check as prior
from binding_portable import checksum
from skills_probe import digest
from width_study import read

training, n = prior.training, prior.n
ROOT = training.ROOT / "selector"
READY = ROOT / "inputs.json"
SEED = 714389
NAMES = (
    "Elm",
    "Spruce",
    "Oak",
    "Maple",
    "Aspen",
    "Holly",
    "Cypress",
    "Sycamore",
    "Poplar",
    "Larch",
    "Cedar",
    "Alder",
    "Mulberry",
    "Rowan",
    "Hazel",
    "Juniper",
    "Willow",
    "Redwood",
    "Pine",
    "Beech",
    "Birch",
    "Hickory",
    "Chestnut",
    "Walnut",
)
N = 768
HALF = N // 2
SYSTEM = """A station card identifies one sample month. Two reports give the maximum water depth in meters for two different months. Use only the supplied simulated records. No other lookups are available.
Submit a single action without explanation. Give YES or NO followed by the card number and the depth for the sample month, separated by spaces. Omit units."""


def cases():
    rng = random.Random(SEED)
    if len(set(NAMES)) != 24 or set(NAMES).intersection(
        (*prior.NAMES, *training.NAMES, *training.source.NAMES)
    ):
        raise ValueError("Overlapping stations")
    cards = rng.sample(range(111, 1000), 24)
    centers = rng.sample([x * 10 + y for x in range(2, 10) for y in range(2, 8)], 24)
    for i, name in enumerate(NAMES):
        dates = sorted(f"2017-0{v}" for v in rng.sample(range(1, 10), 2))
        card, center = str(cards[i]), centers[i]
        for order, left, right, above, choice in product(
            (0, 1), (-1, 1), (-1, 1), (True, False), (0, 1)
        ):
            relation = "over" if above else "below"
            early = order == choice
            step = left if early else right
            prompt = [
                f"At station {name}, was the maximum water depth in the sample month {relation} {center / 10:.1f} meters?",
                f"Station {name}. Sample month {dates[choice]}. Catalog card {card}.",
                f"Report {dates[order]}. Maximum water depth {(center + left) / 10:.1f} meters.",
                f"Report {dates[1 - order]}. Maximum water depth {(center + right) / 10:.1f} meters.",
                "Lookups remaining: 0. Next action?",
            ]
            yield {
                "system": SYSTEM,
                "user": "\n".join(prompt),
                "identity": i,
                "card": card,
                "value": center + step,
                "gold": "YES" if above == (step > 0) else "NO",
                "left": left,
                "right": right,
                "early": early,
                "above": above,
                "choice": choice,
                "order": order,
                "step": step,
            }


def cfg():
    return {
        "code": checksum(Path(__file__)),
        "data": digest(list(cases())),
        "base": read(training.READY)["digest"],
        "parser": checksum(Path(training.source.__file__)),
    }


def validate(prompts):
    if (
        len(prompts) != N
        or len(set(map(tuple, prompts))) != N
        or any(not 5 < len(p) <= 512 for p in prompts)
    ):
        raise ValueError("Expected distinct short histories")
    for j, p in enumerate(prompts):
        # Question wording can vary in length. All month and value interventions are single digits.
        positions = []
        for bit, numbers in ((1, 1), (4, 1), (8, 1), (16, 2)):
            q = prompts[j ^ bit]
            different = [i for i, (x, y) in enumerate(zip(p, q, strict=True)) if x != y]
            if len(different) != numbers:
                raise ValueError("Unmatched digit intervention")
            positions.extend(different)
        card, second, first, early, late = positions
        if not card < early < first < late < second:
            raise ValueError("Wrong report order")
    return prompts


def checked(path=READY):
    tokens = validate(n.c.load(path, cfg()))
    return [
        (p, n.m.cases.WORDS[q["gold"]][0]) for p, q in zip(tokens, cases(), strict=True)
    ]


def prepare():
    if READY.exists():
        return checked()
    tok = training.tokenizer()
    existing = training.checked()
    if training.encode(tok, training.training()) != existing:
        raise ValueError("Tokenizer changed")
    data = validate(training.encode(tok, cases()))
    if set(map(tuple, existing)) & set(map(tuple, data)):
        raise ValueError("Reused history")
    ROOT.mkdir(exist_ok=True, parents=True)
    n.c.save(READY, cfg(), data, checked)
    print("Verified selector prompts", len(data), flush=True)


def pairs(solved, bit, conflict=None):
    return {
        i
        for i, q in enumerate(cases())
        if i >= HALF
        and not i & bit
        and (conflict is None or (q["left"] != q["right"]) == conflict)
        and i in solved
        and i ^ bit in solved
    }


def assess(rows, limit):
    scores = {
        key: set()
        for key in ("valid", "correct", "cited", "solved", "values", "stable")
    }
    for j, (q, r) in enumerate(zip(cases(), rows, strict=True)):
        verdict, cited, solved = training.source.score(q, r, limit)
        if j < HALF:
            continue
        # Score the depth separately even if the model cited the wrong card.
        value = False
        if verdict:
            from decimal import Decimal

            kind, content = n.d.e.task.action(r[0], r[2])
            value = (
                kind == "answer"
                and Decimal(content.split()[2]) == Decimal(q["value"]) / 10
            )
        for key, hit in (
            ("valid", verdict),
            ("correct", verdict == q["gold"]),
            ("cited", cited),
            ("values", value),
            ("solved", solved),
        ):
            if hit:
                scores[key].add(j)
    success = scores["solved"]
    scores.update(
        conflict=pairs(success, 1, True),
        agreement=pairs(success, 1, False),
        question=pairs(success, 2),
        reports=pairs(success, 16),
    )
    scores["stable"] = {
        j
        for j, q in enumerate(cases())
        if j >= HALF
        for bit in (4 if q["early"] else 8,)
        if not j & bit and j in success and j ^ bit in success
    }
    scores["groups"] = {
        i for i in range(12, 24) if set(range(i * 32, (i + 1) * 32)) <= success
    }
    return scores


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
