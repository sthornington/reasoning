"""Unlabeled topic shifts and a sealed factorial test of which records are missing."""

import random
import sys
from functools import cache
from itertools import product
from pathlib import Path

import dense_three_recast_trial as source
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
s = source.fit
d = s.data.d
ROOT = s.ROOT / "domains"
READY, REF = ROOT / "panel.json", ROOT / "reference.json"
SEED = 115804
# Noun, source, measurement, field, final-answer quantity.
DOMAINS = (
    ("factory", "Production", "mean daily output", "Mean output", "output"),
    ("basin", "Hydrology", "highest lake level", "High level", "level"),
    ("site", "Traffic", "peak vehicle count", "Peak count", "count"),
    ("lab", "Chemistry", "lowest sample acidity", "Minimum acidity", "acidity"),
    ("campus", "Energy", "peak heating load", "Heating load", "load"),
    ("mine", "Extraction", "daily mineral yield", "Mineral yield", "yield"),
    ("garden", "Botany", "mean plant height", "Plant height", "height"),
    ("plot", "Forestry", "average tree density", "Tree density", "density"),
    ("building", "Housing", "typical water usage", "Water usage", "usage"),
    ("trail", "Parks", "mean snow depth", "Snow depth", "depth"),
    ("bridge", "Transit", "largest axle load", "Axle load", "load"),
    ("museum", "Visitors", "mean daily attendance", "Attendance", "attendance"),
    ("road", "Monitoring", "highest noise level", "Noise level", "level"),
    ("silo", "Storage", "average grain moisture", "Grain moisture", "moisture"),
    ("farm", "Harvest", "average crop weight", "Crop weight", "weight"),
    ("warehouse", "Logistics", "maximum shipping delay", "Shipping delay", "delay"),
    ("reservoir", "Survey", "mean dissolved oxygen", "Oxygen level", "oxygen level"),
    ("array", "Solar", "peak solar intensity", "Solar intensity", "intensity"),
)
TOPICS, SUBJECTS, STATES = 16, 12, 10
TRAIN = TOPICS * SUBJECTS * STATES
HELD = 2 * SUBJECTS * 2 * 8
N = TRAIN + HELD


def system(index):
    noun, service, measurement, _field, value = DOMAINS[index]
    return (
        d.c.s.base.source.e.SYSTEM.replace("exhibit", noun)
        .replace("USGS", service)
        .replace("largest global earthquake magnitude", measurement)
        .replace("measured magnitude", "measured " + value)
    )


@cache
def examples():
    doc = d.checked()
    qs = list(d.examples(doc["names"]))[: d.N]
    result = []
    # Same subjects, states and numerical contents in every calibration topic.
    for index, (noun, service, measurement, field, _) in enumerate(DOMAINS[:TOPICS]):
        for i in range(SUBJECTS):
            start = 40 * i + 10 * (i % 4)
            for q in qs[start : start + 10]:
                user = (
                    q["user"]
                    .replace("exhibit", noun)
                    .replace("Exhibit", noun.capitalize())
                    .replace("USGS", service)
                    .replace("largest global earthquake magnitude", measurement)
                    .replace("Maximum magnitude", field)
                )
                result.append(dict(q, system=system(index), user=user, domain=index))
    if len(result) != TRAIN or [q["state"] for q in result] != list(range(10)) * (
        TRAIN // 10
    ):
        raise ValueError("Calibration alignment changed")
    return result


def new_names(tok):
    exclude = d.forbidden() | set(d.checked()["names"]) | set(s.data.checked()["novel"])
    names = sorted({a + b for a, b in product(d.ROOTS, d.ENDINGS)} - exclude)
    random.Random(SEED).shuffle(names)
    selected = []
    for name in names:
        tokens = tok.encode(" " + name, add_special_tokens=False)
        if (
            len(tokens) == 2
            and len(tok.encode(name, add_special_tokens=False)) == 2
            and tok.encode(" FACT " + name, add_special_tokens=False)
            == d.c.s.WORDS[d.c.s.FACT] + tokens
        ):
            selected.append(name)
            if len(selected) == 2 * SUBJECTS:
                return selected
    raise ValueError("Insufficient new names")


def questions(names):
    if (
        len(names) != 2 * SUBJECTS
        or len(set(names)) != len(names)
        or set(names)
        & (d.forbidden() | set(d.checked()["names"]) | set(s.data.checked()["novel"]))
    ):
        raise ValueError("Leaked subject")
    result = []
    for k in range(TOPICS, TOPICS + 2):
        rng = random.Random(SEED + 1)
        noun, service, measurement, field, _ = DOMAINS[k]
        for i in range(SUBJECTS):
            target, foil = names[2 * i : 2 * i + 2]
            month = rng.randrange(1, 9)
            date = f"{2001 + i}-0{month}"
            other = f"{2001 + i}-0{month + 1}"
            decoy = names[(2 * i + 3) % len(names)]
            code = rng.randrange(200, 700)
            value = rng.randrange(58, 84)
            for side in (-1, 1):
                above = bool(i % 2)
                op = "at least" if above else "less than"
                cutoff = (value - side * 2) / 10
                verdict = "YES" if (side > 0) == above else "NO"
                ask = f"For {noun} {target}, was the {measurement} in its sample month {op} {cutoff:.1f}?"
                for has, match, noise in product((0, 1), repeat=3):
                    record = f"{target if has else foil} {noun}. Sample month {date}. Catalog card {code}."
                    irrelevant = f"{decoy} {noun}. Sample month 1998-12. Catalog card {810 + noise}."
                    obs = f"{service} {date if match else other}. {field} {value / 10:.1f}. Event ev{8134170 + i}."
                    lines = [record, irrelevant]
                    if i % 2:
                        lines.reverse()
                    lines.insert(0 if k > TOPICS else 2, obs)
                    user = "\n".join(
                        [ask, *lines, "Lookups remaining: 2. Next action?"]
                    )
                    gold = (
                        "FACT " + target
                        if not has
                        else "WEB " + date
                        if not match
                        else f"{verdict} {code} {value / 10:.1f}"
                    )
                    result.append(
                        {
                            "system": system(k),
                            "user": user,
                            "gold": gold,
                            "index": i,
                            "domain": k,
                        }
                    )
    return result


def config():
    return {
        "script": checksum(SCRIPT),
        "seed": SEED,
        "source": [read(p)["digest"] for p in (d.READY, s.data.READY)],
        "encoder": checksum(Path(d.c.s.base.transfer.__file__)),
        "tokenizer": checksum(d.c.s.tokenizer_path() / "tokenizer.json"),
    }


def factorial(rows):
    if len(rows) % 8 or not rows:
        raise ValueError("Incomplete matched grid")
    for start in range(0, len(rows), 8):
        block = rows[start : start + 8]
        if len(set(map(len, block))) != 1:
            raise ValueError("Unequal lengths")
        diffs = []
        for flag in (4, 2, 1):
            changes = [
                {
                    i
                    for i, (a, b) in enumerate(zip(v, block[j ^ flag], strict=True))
                    if a != b
                }
                for j, v in enumerate(block)
            ]
            if any(x != changes[0] for x in changes) or not (
                1 <= len(changes[0]) <= (2 if flag == 4 else 1)
            ):
                raise ValueError("Unexpected changed positions")
            diffs.append(changes[0])
        if len(set.union(*diffs)) != sum(map(len, diffs)):
            raise ValueError("Overlapping interventions")


def validate(doc):
    qs = examples() + questions(doc["names"])
    rows = doc["prompts"]
    if (
        len(qs) != N
        or len(rows) != N
        or doc["problems"] != digest(qs)
        or len(set(map(tuple, rows))) != N
        or any(
            x[:2] != [1, 17]
            or not 4 < len(x) < 488
            or any(type(v) is not int or not 0 <= v < 131072 for v in x)
            for x in rows
        )
    ):
        raise ValueError("Changed panel")
    factorial(rows[TRAIN:])
    earlier = set(map(tuple, s.orig.examples()[0]))
    for t in s.data.TRAIN:
        earlier.update(tuple(x[2:]) for x in s.capture.inputs(t))
    earlier.update(tuple(x[2:]) for x in source.inputs(source.PANEL))
    if earlier & set(map(tuple, rows)):
        raise ValueError("Overlapping prompts")
    return doc


@cache
def checked(file=READY):
    return validate(s.f.STORE.load(file, config()))


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        d.c.s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    names = new_names(tok)
    qs = examples() + questions(names)
    prompts = []
    for q in qs:
        x, y = d.c.s.base.transfer.encode(tok, q)
        if tok.decode(y[:-1]).strip() != q["gold"] or len(x) + len(y) >= 488:
            raise ValueError("Incorrect encoding")
        prompts.append(x)
    doc = {"names": names, "problems": digest(qs), "prompts": prompts}
    validate(doc)
    ROOT.mkdir(exist_ok=True, parents=True)
    s.f.STORE.save(READY, config(), doc, checked)
    print("Verified matched calibration and unseen cases", TRAIN, HELD, flush=True)


@cache
def teacher():
    z = isolated(source.reference)
    z.N, z.DEST = HELD, REF
    z.exam = lambda: questions(checked()["names"])
    prior = z.config
    z.config = lambda: {
        **prior(),
        "panel": read(READY)["digest"],
        "script": checksum(SCRIPT),
    }
    check = z.checked
    z.checked = lambda file=REF: check(file)
    return z


def job():
    from campaign import Work

    return Work(
        "domain-panel",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--domain-panel"),
        (s.data.READY, d.READY),
    )


def teacher_job():
    from campaign import Work

    return Work(
        "domain-reference",
        REF,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "reference"),
        (READY, source.reference.DEST),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["reference"]:
            teacher().run()
        else:
            prepare()
