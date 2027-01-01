"""Withheld transfer test varying inequality language, evidence and record order."""

import random
import sys
from functools import cache
from itertools import product
from pathlib import Path

import dense_three_month_test as previous
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = previous.ROOT / "inequality"
READY, REF = ROOT / "panel.json", ROOT / "teacher.json"
data, d, STORE = previous.data, previous.d, previous.STORE
SEED = 351477
TOPICS = (
    ("tunnel", "Ventilation", "peak air speed", "Air speed", "speed"),
    ("orchard", "Agronomy", "mean fruit weight", "Fruit weight", "weight"),
)
PHRASES = (
    ("at least", "less than"),
    ("above", "below"),
    ("no lower than", "lower than"),
    ("more than", "no more than"),
)
layout = isolated(data)
layout.DOMAINS = TOPICS
selector = isolated(previous)
selector.SEED = SEED
N = 768


def excluded():
    return previous.excluded() | set(previous.checked()["names"])


selector.excluded = excluded
select = selector.select


def examples(names):
    if len(names) != 24 or len(set(names)) != 24:
        raise ValueError("Unmatched subjects")
    rng = random.Random(SEED)
    out = []
    for j, target in enumerate(names):
        topic = j % 2
        noun, service, measure, field, _ = TOPICS[topic]
        date = f"{2020 + j // 12}-{j % 12 + 1:02d}"
        ident = rng.randrange(200, 700)
        card = f"{target} {noun}. Sample month {date}. Catalog card {ident}."
        other = f"{names[(j + 5) % 24]} {noun}. Sample month 2017-10. Catalog card {810 + j}."
        cards = [card, other] if (j // 2) % 2 else [other, card]
        cutoff = rng.randint(49, 83)
        for order, word, side, above in product(range(2), range(4), range(2), range(2)):
            phrase = PHRASES[word][side]
            value = cutoff + (2 if above else -2)
            ask = f"For {noun} {target}, was the {measure} in its sample month {phrase} {cutoff / 10:.1f}?"
            obs = f"{service} {date}. {field} {value / 10:.1f}. Event ev{7621020 + j}."
            lines = cards + [obs] if order == 0 else [obs] + cards
            verdict = "YES" if bool(above) != (side == 1) else "NO"
            out.append(
                {
                    "system": layout.system(topic),
                    "topic": topic,
                    "user": "\n".join(
                        [ask, *lines, "Lookups remaining: 2. Next action?"]
                    ),
                    "gold": f"{verdict} {ident} {value / 10:.1f}",
                    "order": order,
                    "word": word,
                    "side": side,
                    "above": above,
                    "unit": j,
                }
            )
    return out


def config():
    return {
        "source": read(previous.READY)["digest"],
        "script": checksum(SCRIPT),
        "seed": SEED,
        "tokenizer": data.config(),
        "parent": checksum(previous.SCRIPT),
    }


def validate(doc):
    names = doc["names"]
    qs = examples(names)
    seq = doc["prompts"]
    keys = set(map(tuple, seq))
    if (
        len(seq) != N
        or len(qs) != N
        or len(keys) != N
        or set(names) & excluded()
        or doc["cases"] != digest(qs)
        or any(
            keys.intersection(map(tuple, k.checked()["prompts"]))
            for k in (previous, previous.previous, data)
        )
    ):
        raise ValueError("Duplicate or contaminated histories")
    for i, (q, x) in enumerate(zip(qs, seq, strict=True)):
        if (
            x[:2] != [1, 17]
            or not 4 < len(x) < 488
            or any(type(k) != int or not 0 <= k < 131072 for k in x)
        ):
            raise ValueError("Invalid history encoding")
        v = seq[i ^ 1]
        if len(v) != len(x) or sum(a != b for a, b in zip(x, v, strict=True)) not in (
            1,
            2,
        ):
            raise ValueError("Unexpected observation change")
        if (
            q["user"].splitlines()[0] != qs[i ^ 1]["user"].splitlines()[0]
            or q["gold"][:2] == qs[i ^ 1]["gold"][:2]
        ):
            raise ValueError("Unmatched reversal")
        if (
            sorted(q["user"].splitlines()) != sorted(qs[i ^ 16]["user"].splitlines())
            or q["gold"] != qs[i ^ 16]["gold"]
        ):
            raise ValueError("Changed order control")
        if (
            qs[i ^ 2]["user"].splitlines()[1:] != q["user"].splitlines()[1:]
            or qs[i ^ 2]["gold"].split()[1:] != q["gold"].split()[1:]
            or qs[i ^ 2]["gold"].split()[0] == q["gold"].split()[0]
        ):
            raise ValueError("Incorrect direction change")
    return doc


@cache
def checked(file=READY):
    return validate(STORE.load(file, config()))


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        d.c.s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    names = select(tok)
    cases = examples(names)
    seq = []
    for q in cases:
        x, y = d.c.s.base.transfer.encode(tok, q)
        if tok.decode(y[:-1]).strip() != q["gold"] or len(x) + len(y) >= 488:
            raise ValueError("Incorrect answer encoding")
        seq.append(x)
    ROOT.mkdir(parents=True, exist_ok=True)
    obj = {"names": names, "prompts": seq, "cases": digest(cases)}
    validate(obj)
    STORE.save(READY, config(), obj, checked)
    print("Sealed new histories", N, flush=True)


@cache
def exam():
    return examples(checked()["names"])


@cache
def teacher():
    z = isolated(data.source.reference)
    z.N, z.DEST, z.exam = N, REF, exam
    prior = z.config
    z.config = lambda: {
        **prior(),
        "panel": read(READY)["digest"],
        "script": checksum(SCRIPT),
    }
    check = z.checked
    z.checked = lambda file=REF: check(file)
    return z


def jobs():
    from campaign import Work

    yield Work(
        "decision-rule-panel",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--rule-panel"),
        (previous.READY,),
    )
    yield Work(
        "decision-rule-teacher",
        REF,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "teacher"),
        (READY, previous.REF),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["teacher"]:
            teacher().run()
        else:
            prepare()
