"""Preserve evidence across two topic changes. Seal a third with fresh subjects."""

import random
from functools import cache
from itertools import product
from pathlib import Path

import dense_three_translate_trial as previous
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

t, x, parent = previous.t, previous.x, previous.fit
d = x.d
ROOT = parent.ROOT / "topic"
SCRIPT = Path(__file__)
READY = ROOT / "panel.json"
TIDE, POWER, WIND = ("tide", "power", "wind")
TRAIN = (TIDE, POWER)
SEED = 182941
N = 2064
HELD = d.EXAM
DOMAINS = {
    TIDE: ("harbor", "Ocean", "highest tide", "High tide", "tide"),
    POWER: ("plant", "Grid", "peak electrical demand", "Peak demand", "demand"),
    WIND: ("airport", "Aviation", "maximum wind speed", "Maximum speed", "speed"),
}


def recast(q, topic, name):
    if q["domain"] or topic not in DOMAINS:
        raise ValueError("Expect an earthquake source")
    noun, service, measurement, field, value = DOMAINS[topic]
    system = (
        q["system"]
        .replace("exhibit", noun)
        .replace("USGS", service)
        .replace("largest global earthquake magnitude", measurement)
        .replace("measured magnitude", "measured " + value)
    )
    before, body = q["user"].split("\n", 1)
    if name not in before or not before.endswith("?"):
        raise ValueError("Missing subject")
    op = "at least" if q["above"] else "less than"
    cut = before.split(op + " ")[-1]
    if len(cut) != 4 or cut[1] != "." or not (cut[0] + cut[2]).isdigit():
        raise ValueError("Changed decision threshold")
    if topic == TIDE:
        question = (
            f"For {noun} {name}, was the {measurement} in its sample month {op} {cut}"
        )
    elif topic == POWER:
        question = f"{noun.capitalize()} {name}. Was the {measurement} during the assigned month {op} {cut}"
    else:
        question = f"Did {name} {noun} record a {measurement} of {op} {cut[:-1]} in its sample month?"
    body = (
        body.replace("exhibit", noun)
        .replace("USGS", service)
        .replace("Maximum magnitude", field)
    )
    return dict(q, system=system, user=question + "\n" + body, domain=topic)


def subjects(tok, exclude):
    choices = sorted(
        (
            {a + b for a, b in product(d.ROOTS, ["", *d.ENDINGS])}
            | {
                "Leaf",
                "Pond",
                "Boat",
                "Lane",
                "Star",
                "Lake",
                "Pipe",
                "Sand",
                "Dog",
                "Beach",
                "House",
                "Car",
                "Lime",
                "Hall",
                "Plant",
                "Grass",
                "Road",
                "Air",
                "Cap",
                "Park",
                "Dock",
                "Rail",
                "Gold",
                "Cave",
            }
        )
        - set(exclude)
        - d.forbidden()
    )
    random.Random(SEED).shuffle(choices)
    by_length = [[], [], []]
    for name in choices:
        enc = tok.encode(" " + name, add_special_tokens=False)
        n = len(enc)
        if (
            1 <= n <= 3
            and len(by_length[n - 1]) < 4
            and tok.encode(" FACT " + name, add_special_tokens=False)
            == d.c.s.WORDS[d.c.s.FACT] + enc
        ):
            by_length[n - 1].append(name)
    if list(map(len, by_length)) != [4, 4, 4]:
        raise ValueError("Missing novel subjects")
    return [n for names in zip(*by_length, strict=True) for n in names]


def questions(doc, topic, novel):
    names = doc["names"]
    branch = isolated(d)
    if topic == WIND:
        names = names[: d.TRAIN] + novel
        branch.SEED = SEED
        rows = list(branch.examples(names))[d.N : d.N + HELD]
    else:
        rows = list(branch.examples(names))[: d.N]
    return [recast(q, topic, names[q["index"]]) for q in rows]


def config():
    return {
        "driver": checksum(SCRIPT),
        "source": read(d.READY)["digest"],
        "cases": d.config(),
        "development": digest(parent.trace.inputs()),
        "transfer": read(previous.fresh.p.SEAL)["digest"],
        "encoder": checksum(Path(d.c.s.base.transfer.__file__)),
    }


def prefixes(rows, source):
    return [x0 for x0, _ in rows] + [
        rows[i][0] + rows[i][1][:k] for i, k, _ in d.train(source)
    ]


def validate(doc):
    old = d.checked()
    names = doc["novel"]
    if (
        len(names) != 12
        or len(set(names)) != 12
        or set(names) & (set(old["names"]) | d.forbidden())
    ):
        raise ValueError("New subjects overlap")
    seen = set(map(tuple, parent.trace.inputs() + x.inputs() + previous.fresh.inputs()))
    for topic in (*TRAIN, WIND):
        rows = doc[topic]
        qs = questions(old, topic, names)
        if len(rows) != (HELD if topic == WIND else d.N) or doc[
            topic + "_digest"
        ] != digest(qs):
            raise ValueError("Unexpected panel")
        for i, ((seq, y), q) in enumerate(zip(rows, qs, strict=True)):
            tag = q["gold"].split()[0]
            length = {"FACT": 4 + q["index"] % 3, "WEB": 11, "YES": 10, "NO": 10}[tag]
            if (
                seq[:2] != [1, 17]
                or y[-1] != 2
                or 2 in y[:-1]
                or len(y) != length
                or y[: len(d.c.s.WORDS[tag])] != d.c.s.WORDS[tag]
                or len(seq) + len(y) >= 488
                or any(type(v) != int or not 0 <= v < 131072 for v in seq + y)
                or (topic != WIND and y != old["data"][i][1])
            ):
                raise ValueError("Bad tokens or changed target")
        group = [a for a, _ in rows] if topic == WIND else prefixes(rows, old)
        ids = set(map(tuple, group))
        if len(ids) != (HELD if topic == WIND else N) or ids & seen:
            raise ValueError("Repeated prompt or development overlap")
        seen.update(ids)
    return doc


@cache
def checked(file=READY):
    return validate(t.j.c.load(file, config()))


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        d.c.s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    old = d.checked()
    doc = {"novel": subjects(tok, old["names"])}
    for topic in (*TRAIN, WIND):
        qs = questions(old, topic, doc["novel"])
        rows = []
        for q in qs:
            seq, y = d.c.s.base.transfer.encode(tok, q)
            if tok.decode(y[:-1]).strip() != q["gold"]:
                raise ValueError("Changed reply")
            rows.append([seq, y])
        doc[topic], doc[topic + "_digest"] = rows, digest(qs)
    ROOT.mkdir(exist_ok=True, parents=True)
    t.j.c.save(READY, config(), doc, lambda f: validate(t.j.c.load(f, config())))
    print("Verified new training pairs and sealed subjects", 2 * N, HELD, flush=True)


def job():
    from campaign import Work

    return Work(
        "topic-cases",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--topic-cases"),
        (parent.READY, d.READY, previous.fresh.p.SEAL),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
