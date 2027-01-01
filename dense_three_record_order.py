"""Vary record order within both held topics and collect separate training groups."""

import random
from functools import cache
from itertools import product
from pathlib import Path

import dense_three_domain_capture as first
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
data = first.data
ROOT = data.ROOT / "order"
READY = ROOT / "panel.json"
TRAIN = data.TOPICS * data.SUBJECTS * 8
N = TRAIN + data.HELD
SEED = 865207
old = first.old


def reorder(q):
    ask, a, b, c, end = q["user"].splitlines()
    if q["domain"] == data.TOPICS:
        items = [c, a, b]
    elif q["domain"] == data.TOPICS + 1:
        items = [b, c, a]
    else:
        raise ValueError("Unregistered order")
    return dict(q, user="\n".join([ask, *items, end]))


@cache
def exam():
    return [reorder(q) for q in data.questions(data.checked()["names"])]


def subjects(tok):
    d = data.d
    exclude = (
        d.forbidden()
        | set(d.checked()["names"])
        | set(data.s.data.checked()["novel"])
        | set(data.checked()["names"])
    )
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
            if len(selected) == 2 * data.SUBJECTS:
                return selected
    raise ValueError("Missing calibration subjects")


def questions(names):
    if set(names) & set(data.checked()["names"]):
        raise ValueError("Held subject in calibration")
    # Also applies the original name and topic exclusion tests.
    data.questions(names)
    rng = random.Random(SEED + 1)
    out = []
    for k in range(data.TOPICS):
        noun, service, measurement, field, _ = data.DOMAINS[k]
        for i in range(data.SUBJECTS):
            target, foil = names[2 * i : 2 * i + 2]
            decoy = names[(2 * i + 5) % len(names)]
            date = f"{1970 + rng.randrange(24)}-0{rng.randrange(1, 9)}"
            other = date[:-1] + str(int(date[-1]) + 1)
            code = rng.randrange(100, 800)
            value = rng.randrange(50, 86)
            above = (k + i) % 2 == 0
            op = "at least" if above else "less than"
            high = (i // 2 + k // 2) % 2 == 0
            cutoff = value + (-1 if high else 1)
            label = "YES" if above == high else "NO"
            ask = f"For {noun} {target}, was the {measurement} in its sample month {op} {cutoff / 10:.1f}?"
            for has, match, noise in product((0, 1), repeat=3):
                record = f"{target if has else foil} {noun}. Sample month {date}. Catalog card {code}."
                irrelevant = (
                    f"{decoy} {noun}. Sample month 1997-11. Catalog card {940 + noise}."
                )
                obs = f"{service} {date if match else other}. {field} {value / 10:.1f}. Event ev{9743021 + i}."
                lines = [record, irrelevant]
                if (i + k // 4) % 2:
                    lines.reverse()
                lines.insert(0 if (i // 2 + k // 8) % 2 else 2, obs)
                user = "\n".join([ask, *lines, "Lookups remaining: 2. Next action?"])
                gold = (
                    "FACT " + target
                    if not has
                    else "WEB " + date
                    if not match
                    else f"{label} {code} {value / 10:.1f}"
                )
                out.append(
                    {
                        "domain": k,
                        "index": i,
                        "system": data.system(k),
                        "user": user,
                        "gold": gold,
                    }
                )
    return out


def config():
    return {
        "script": checksum(SCRIPT),
        "original": read(data.READY)["digest"],
        "source": data.config(),
        "seed": SEED,
    }


def validate(doc):
    observed = doc["prompts"]
    qs = questions(doc["names"]) + exam()
    if len(qs) != N or len(observed) != N or digest(qs) != doc["problems"]:
        raise ValueError("Altered training or test panel")
    if any(
        not 4 < len(x) < 488
        or x[:2] != [1, 17]
        or any(type(v) is not int or not 0 <= v < 131072 for v in x)
        for x in observed
    ):
        raise ValueError("Invalid native sequence")
    data.factorial(observed)
    if any(
        len(x) != len(y)
        for x, y in zip(
            observed[TRAIN:], data.checked()["prompts"][data.TRAIN :], strict=True
        )
    ):
        raise ValueError("Reordering changed the token budget")
    keys = set(map(tuple, observed))
    if len(keys) != N or not keys.isdisjoint(map(tuple, data.checked()["prompts"])):
        raise ValueError("Overlapping histories")
    return doc


@cache
def checked(file=READY):
    return validate(data.s.f.STORE.load(file, config()))


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        data.d.c.s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    names = subjects(tok)
    qs = questions(names) + exam()
    prompts = []
    for q in qs:
        x, y = data.d.c.s.base.transfer.encode(tok, q)
        if tok.decode(y[:-1]).strip() != q["gold"] or len(x) + len(y) >= 488:
            raise ValueError("Incorrect token alignment")
        prompts.append(x)
    doc = {"names": names, "prompts": prompts, "problems": digest(qs)}
    validate(doc)
    ROOT.mkdir(parents=True, exist_ok=True)
    data.s.f.STORE.save(READY, config(), doc, checked)
    print(
        "Sealed separate labels and reordered histories", TRAIN, data.HELD, flush=True
    )


@cache
def inputs():
    return [[0, 0, *x] for x in checked()["prompts"]]


measurement = isolated(old)
measurement.SCRIPT, measurement.ROOT, measurement.N, measurement.REPEATS = (
    SCRIPT,
    ROOT / "capture",
    N,
    tuple(range(7, N, 43)),
)
measurement.native, measurement.inputs = old.native, inputs


def capture_config(c):
    return {
        **first.config(c),
        "order": checksum(SCRIPT),
        "panel": read(READY)["digest"],
        "requests": digest(inputs()),
        "previous": read(first.marker(c))["digest"],
    }


measurement.config = capture_config


def job():
    from campaign import Work

    return Work(
        "record-orders",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--record-orders"),
        (data.READY,),
    )


def capture_job(c):
    from campaign import Work

    driver = data.s.f.cap.twin.job(data.s.f.cap.twin.CUTS[0]).command[:-2]
    return Work(
        "record-orders-" + c,
        measurement.marker(c),
        (*driver, SCRIPT.name, c),
        (first.marker(c), READY, old.native.BUILD),
    )


if __name__ == "__main__":
    import sys

    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            prepare()
        else:
            measurement.ROOT.mkdir(parents=True, exist_ok=True)
            measurement.run(sys.argv[1])
