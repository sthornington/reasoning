"""Separate source, cutoff and forced-verdict changes before the last digit."""

import random
import sys
from itertools import product
from pathlib import Path

import dense_citation_capture as prior
from binding_portable import checksum
from skills_probe import digest
from width_study import read

cap, source = prior.cap, prior.cases
ROOT = prior.ROOT / "queries"
READY = ROOT / "inputs.json"
NAMES = (
    "Park",
    "Road",
    "Bridge",
    "Pier",
    "Town",
    "Court",
    "Yard",
    "Fort",
    "Gate",
    "Shore",
    "Lane",
    "Dock",
    "Post",
    "Port",
    "Mill",
    "Point",
)
SEED = 87164
N, HOLDOUT = 384, 192
NONE = "none"
DIGITS = tuple(range(1048, 1058))


def fresh():
    rng = random.Random(SEED)
    if len(set(NAMES)) != 16 or set(NAMES) & set(source.NAMES):
        raise ValueError("Reused name")
    cards = rng.sample(
        sorted(set(range(111, 1000)) - {int(q["card"]) for q in source.cases()}), 16
    )
    for station, name in enumerate(NAMES):
        date = sorted(f"2014-0{m}" for m in rng.sample(range(1, 10), 2))
        unit = rng.randrange(2, 10) * 10
        nums = sorted(rng.sample(range(1, 10), 4))
        cuts, values = (nums[:2], nums[2:]) if station % 2 else (nums[2:], nums[:2])
        if station & 2:
            values.reverse()
        word = "over" if station & 4 else "below"
        for order, cut, month in product((0, 1), repeat=3):
            card = str(cards[station])
            center = unit + cuts[cut]
            first, second = unit + values[order], unit + values[1 - order]
            value = unit + values[month]
            text = [
                f"At station {name}, was the maximum water depth in the sample month {word} {center / 10:.1f} meters?",
                f"Station {name}. Sample month {date[month]}. Catalog card {card}.",
                f"Report {date[order]}. Maximum water depth {first / 10:.1f} meters.",
                f"Report {date[1 - order]}. Maximum water depth {second / 10:.1f} meters.",
                "Lookups remaining: 0. Next action?",
            ]
            yield {
                "system": source.SYSTEM,
                "user": "\n".join(text),
                "identity": station,
                "card": card,
                "value": value,
                "step": value - center,
                "left": first - center,
                "right": second - center,
                "early": order == month,
                "gold": "YES" if ((value > center) == (word == "over")) else "NO",
            }


def blocks():
    initial = list(source.cases())
    new = list(fresh())
    for i in range(16):
        # Use existing stations 0-7 for discovery and 12-19 for replication.
        offset = 32 * (i if i < 8 else i + 4)
        orig = offset + 16 * (i % 2) + 2 * ((i // 2) % 2)
        opposite = orig + 4 + 4 * ((i // 4) % 2)
        equal = orig + 12 * (i % 2)
        for j in range(8):
            yield i, "same", i * 8 + j, new[i * 8 + j]
        for label, base in (("conflict", opposite), ("equal", equal)):
            for j in (base, base + 1):
                yield i, label, j, initial[j]


def cfg():
    return {
        "code": checksum(Path(__file__)),
        "prior": source.cfg(),
        "tokens": read(source.READY)["digest"],
        "data": digest(list(blocks())),
    }


def positions(tokens):
    slots = [
        i
        for i in range(2, len(tokens))
        if tokens[i] in DIGITS and tokens[i - 1] == 1046 and tokens[i - 2] in DIGITS
    ]
    if len(slots) != 3:
        raise ValueError("Unexpected decimal count")
    return slots


def samples(fresh_ids):
    ids = read(prior.trial.capture().stage(cap.PEAK).marker(cap.PEAK))["data"]["tokens"]
    if tuple(ids[4:14]) != DIGITS or ids[3] != 1046 or len(fresh_ids) != 128:
        raise ValueError("Vocabulary mismatch")
    old = source.checked()
    for station, kind, j, q in blocks():
        tokens = fresh_ids[j] if kind == "same" else old[j][0]
        slots = positions(tokens)
        center = q["value"] - q["step"]
        amounts = [center, center + q["left"], center + q["right"]]
        if [tokens[t] for t in slots] != [DIGITS[x % 10] for x in amounts] or len(
            {x // 10 for x in amounts}
        ) != 1:
            raise ValueError("Wrong digits")
        a = 1 if q["early"] else 2
        if amounts[a] != q["value"]:
            raise ValueError("Incorrect card source")
        for w in ("YES", "NO"):
            prefix = cap.source.labels(f"{w} {q['card']} {center // 10}.0", ids)[:-2]
            sequence = tokens + prefix
            yield station, kind, sequence, slots, a, amounts


def changed(x, y):
    return [i for i, (a, b) in enumerate(zip(x, y, strict=True)) if a != b]


def validate(values):
    samples0 = list(samples(values))
    if len(samples0) != N or len({tuple(s[2]) for s in samples0}) != N:
        raise ValueError("Repeated questions")
    for i, (station, kind, x, slots, which, amounts) in enumerate(samples0):
        if (
            station != i // 24
            or len(x) > 512
            or x[-1] != 1046
            or changed(x, samples0[i ^ 1][2]) != [len(x) - 8]
        ):
            raise ValueError("Unexpected verdict difference")
        j = samples0[i ^ 2]
        month = changed(x, j[2])
        if (
            len(month) != 1
            or not slots[0] < month[0] < slots[1]
            or which + j[4] != 3
            or j[5] != amounts
        ):
            raise ValueError("Not a card switch")
        center, l, r = amounts
        if kind == "same":
            other = samples0[i ^ 4]
            flip = samples0[24 * station + ((i % 24) ^ 8)]
            if (
                changed(x, other[2]) != [slots[0]]
                or len({center, l, r, other[5][0]}) != 4
                or (l - center) * (r - center) <= 0
                or (l - center) * (l - other[5][0]) <= 0
                or flip[5][flip[4]] != amounts[which]
                or flip[5][1:] != [r, l]
            ):
                raise ValueError("Revealed decision or changed sources")
        elif (
            (kind == "equal") != (l == r)
            or abs(center - l) != 1
            or abs(center - r) != 1
        ):
            raise ValueError("Unmatched original questions")
    return samples0


def checked(path=READY):
    return validate(source.n.c.load(path, cfg()))


def prepare():
    if READY.exists():
        return checked()
    encode = source.training.encode
    tok = source.training.tokenizer()
    if encode(tok, source.cases()) != [p for p, _ in source.checked()]:
        raise ValueError("Tokenizer changed")
    values = encode(tok, fresh())
    validate(values)
    ROOT.mkdir(parents=True, exist_ok=True)
    source.n.c.save(READY, cfg(), values, checked)
    print("Verified digit interventions", N, flush=True)


def job():
    from campaign import Work

    return Work(
        "source-digit-inputs",
        READY,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--source-digits"),
        (source.READY, prior.trial.capture().stage(cap.PEAK).marker(cap.PEAK)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) != 1:
            raise ValueError("Extra arguments")
        prepare()
