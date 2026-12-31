"""Create paired records at identical token positions on the training exhibits."""

import random
from pathlib import Path

import dense_boundary_cases as source
from binding_portable import checksum
from skills_probe import digest
from width_study import read

ROOT = source.ROOT / "clutter"
READY = ROOT / "inputs.json"
CLEAN, CARD, SHIPPING = FORMS = ("original", "cards", "shipping")
TRAIN = 160
NAMES = (
    "Cloud",
    "Valley",
    "Sunset",
    "Lake",
    "Island",
    "Field",
    "Snow",
    "Stream",
    "Storm",
    "Wave",
    "Hill",
    "River",
    "Spring",
    "Ocean",
    "Forest",
    "Stone",
)
SEED = 782993
n = source.n


def records(question, variant, seed=SEED):
    if variant == CLEAN:
        return []
    if variant not in FORMS:
        raise ValueError("Unknown record")
    target = question["user"].splitlines()[2].split()[-1]
    rng = random.Random(seed + question["identity"])
    names = rng.sample([v for v in NAMES if v != target], 2)
    cards = rng.sample(
        [str(i) for i in range(111, 1000) if str(i) != question["card"]], 2
    )
    months = rng.sample([f"2009-{j:02}" for j in range(1, 13)], 2)
    result = []
    for name, month, card in zip(names, months, cards, strict=True):
        if month in question["user"]:
            raise ValueError("Duplicate month")
        if variant == CARD:
            result.append(f"{name} exhibit. Sample month {month}. Catalog card {card}.")
        else:
            result.append(f"{name} display. Order month {month}. Shipping code {card}.")
    return result


def add(q, form, seed=SEED):
    head, *rest = q["user"].splitlines()
    return {
        **q,
        "user": "\n".join([head, *records(q, form, seed), *rest]),
        "form": form,
    }


def training():
    xs = list(source.cases())[:TRAIN]
    if len(xs) != TRAIN or {q["identity"] for q in xs} != set(range(8)):
        raise ValueError("Wrong split")
    return [add(q, v) for v in FORMS for q in xs]


def config():
    return {
        "script": checksum(Path(__file__)),
        "prior": read(source.READY)["digest"],
        "examples": digest(training()),
        "seed": SEED,
    }


def check_tokens(original, a, b):
    if not all(
        x[:2] == [1, 17]
        and x[-4:] == [34, 35, 6566, 1058]
        and len(x) <= 511
        and all(type(v) is int and 0 <= v < 131072 for v in x)
        for x in (original, a, b)
    ):
        raise ValueError("Bad input")
    if len(a) <= len(original):
        raise ValueError("No additional records")
    changes = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
    if len(changes) != 8 or changes[:4] != changes[4:] or len(set(changes)) != 4:
        raise ValueError("Unmatched label replacement")
    return changes


def validate(data, reference):
    if (
        len(data) != TRAIN * 3
        or len({tuple(q) for q in data}) != len(data)
        or data[:TRAIN] != [seq for seq, _ in reference[:TRAIN]]
    ):
        raise ValueError("Unrecognized training histories")
    changes = [
        check_tokens(*rows)
        for rows in zip(
            data[:TRAIN], data[TRAIN : 2 * TRAIN], data[2 * TRAIN :], strict=True
        )
    ]
    if any(v != changes[0] for v in changes):
        raise ValueError("Changed replacement")
    return data


def checked(path=READY):
    return validate(n.c.load(path, config()), source.checked())


def encode(tok, qs):
    transform = n.m.cases.work.s.lessons.n.transfer.encode
    prompts = []
    for q in qs:
        p, y = transform(tok, q)
        if y != [*n.m.cases.WORDS[q["gold"]], tok.eos_token_id]:
            raise ValueError("Unexpected label")
        prompts.append(p)
    return prompts


def tokenizer():
    from transformers import AutoTokenizer

    live = n.m.cases.trial.s.c.d.prior.live
    return AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )


def prepare():
    if READY.exists():
        return checked()
    data = encode(tokenizer(), training())
    ROOT.mkdir(exist_ok=True, parents=True)
    n.c.save(READY, config(), data, checked)
    print("Verified matched training contexts", len(data), flush=True)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
