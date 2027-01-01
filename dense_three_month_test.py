"""A locked bidirectional month challenge with unseen names and topics."""

import random
import sys
from functools import cache
from itertools import product
from pathlib import Path

import dense_three_record_order as previous
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = previous.ROOT / "months"
READY, REF = ROOT / "panel.json", ROOT / "teacher.json"
data = previous.data
d = data.d
STORE = data.s.f.STORE
SEED = 987443
TOPICS = (
    ("chamber", "Materials", "peak vapor pressure", "Vapor pressure", "pressure"),
    ("meadow", "Ecology", "mean pollen count", "Pollen count", "count"),
)
layout = isolated(data)
layout.DOMAINS = TOPICS
GROUP = 12
HALF = 576
N = HALF * 2


def excluded():
    return (
        d.forbidden()
        | set(d.checked()["names"])
        | set(data.s.data.checked()["novel"])
        | set(data.checked()["names"])
        | set(previous.checked()["names"])
    )


def select(tok):
    pool = sorted({a + b for a, b in product(d.ROOTS, d.ENDINGS)} - excluded())
    random.Random(SEED).shuffle(pool)
    found = []

    def encode(v):
        return tok.encode(v, add_special_tokens=False)

    for name in pool:
        ids = encode(" " + name)
        if (
            len(ids) == len(encode(name)) == 2
            and encode(" FACT " + name) == d.c.s.WORDS[d.c.s.FACT] + ids
        ):
            found.append(name)
        if len(found) == 24:
            return found
    raise ValueError("Not enough new names")


def examples(names):
    if len(names) != 24 or len(set(names)) != 24:
        raise ValueError("Invalid name pairs")
    result = []
    for placement in (0, 2):
        rng = random.Random(SEED + 1)
        for topic, (noun, service, what, field, _) in enumerate(TOPICS):
            for i in range(12):
                target, foil = names[2 * i : 2 * i + 2]
                decoy = names[(2 * i + 7) % 24]
                month = rng.randrange(2, 9)
                year = 2013 + (i + 3 * topic) % 12
                date = f"{year}-{month:02d}"
                code = rng.randrange(210, 760)
                value = rng.randrange(46, 87)
                above = (i // 2 + topic) % 2 == 0
                op = "at least" if above else "less than"
                for sign in (-1, 1):
                    threshold = (value - sign * 2) / 10
                    answer = "YES" if (sign > 0) == above else "NO"
                    ask = f"For {noun} {target}, was the {what} in its sample month {op} {threshold:.1f}?"
                    for has, offset, digit in product((0, 1), (-1, 0, 1), (0, 1)):
                        match = f"{year}-{month + offset:02d}"
                        cards = [
                            f"{target if has else foil} {noun}. Sample month {date}. Catalog card {code}.",
                            f"{decoy} {noun}. Sample month 1996-11. Catalog card {870 + digit}.",
                        ]
                        if (i + topic) % 2:
                            cards.reverse()
                        cards.insert(
                            placement,
                            f"{service} {match}. {field} {value / 10:.1f}. Event ev{7538210 + topic * 24 + i}.",
                        )
                        user = "\n".join(
                            [ask, *cards, "Lookups remaining: 2. Next action?"]
                        )
                        gold = (
                            "FACT " + target
                            if not has
                            else "WEB " + date
                            if offset
                            else f"{answer} {code} {value / 10:.1f}"
                        )
                        result.append(
                            {
                                "system": layout.system(topic),
                                "user": user,
                                "gold": gold,
                                "topic": topic,
                                "subject": i,
                                "offset": offset,
                                "has": has,
                                "placement": placement,
                            }
                        )
    return result


def select_eight(seq, offset):
    if len(seq) % GROUP or offset not in (-1, 1):
        raise ValueError("Missing month comparisons")
    start = 0 if offset < 0 else 4
    return [
        seq[j + k]
        for j in range(0, len(seq), GROUP)
        for k in (start, start + 1, 2, 3, start + 6, start + 7, 8, 9)
    ]


def config():
    return {
        "program": checksum(SCRIPT),
        "prior": read(previous.READY)["digest"],
        "generator": checksum(data.SCRIPT),
        "encoder": data.config(),
        "seed": SEED,
    }


def validate(doc):
    names = doc["names"]
    qs = examples(names)
    seq = doc["prompts"]
    if (
        set(names) & excluded()
        or len(qs) != N
        or len(seq) != N
        or doc["cases"] != digest(qs)
        or any(
            row[:2] != [1, 17]
            or not 4 < len(row) < 488
            or any(type(x) != int or not 0 <= x < 131072 for x in row)
            for row in seq
        )
    ):
        raise ValueError("Unregistered replication")
    keys = set(map(tuple, seq))
    if len(keys) != N or any(
        keys.intersection(map(tuple, z.checked()["prompts"])) for z in (previous, data)
    ):
        raise ValueError("Repeated replication questions")
    for k in (-1, 1):
        data.factorial(select_eight(seq, k))
    for j in range(HALF):
        x, y = qs[j], qs[j + HALF]
        if (
            sorted(x["user"].splitlines()) != sorted(y["user"].splitlines())
            or x["gold"] != y["gold"]
            or len(seq[j]) != len(seq[j + HALF])
        ):
            raise ValueError("History mismatch")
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
        "month-panel",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--month-panel"),
        (previous.READY,),
    )
    yield Work(
        "month-teacher",
        REF,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "teacher"),
        (READY, data.REF),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["teacher"]:
            teacher().run()
        else:
            prepare()
