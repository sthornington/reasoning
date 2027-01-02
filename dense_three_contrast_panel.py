"""Separate training records for teacher contrasts and new language for testing."""

import sys
from functools import cache
from pathlib import Path

import dense_three_inequality_panel as previous
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = previous.ROOT / "contrasts"
READY = ROOT / "panel.json"
STORE = previous.STORE
d = previous.d
N = 768
SEED = 512081
TRAIN = (
    ("at least", "less than"),
    ("greater than", "not greater than"),
    ("higher than", "no higher than"),
    ("not under", "under"),
    ("over", "not over"),
    ("no less than", "at most"),
    ("at or above", "at or below"),
    ("above or equal to", "below or equal to"),
)
TEST = (
    TRAIN[0],
    ("in excess of", "short of"),
    ("no smaller than", "smaller than"),
    ("larger than", "not larger than"),
)
TOPICS = (
    ("canal", "Flow", "peak water speed", "Water speed", "speed"),
    ("field", "Weather", "mean daily rainfall", "Rainfall", "rainfall"),
)
source = previous.previous.previous


def excluded():
    return previous.excluded() | set(previous.checked()["names"])


selector = isolated(previous.previous)
selector.SEED, selector.excluded = SEED, excluded


def make(seed, topics, phrases, names):
    g = isolated(previous)
    g.SEED, g.TOPICS, g.PHRASES = seed, topics, phrases
    g.layout.DOMAINS = topics
    return g.examples(names)


def training(names):
    out = []
    for b in range(2):
        items = make(
            SEED + 1, previous.data.DOMAINS[:2], TRAIN[4 * b : 4 * b + 4], names
        )
        out.extend(
            dict(q, word=q["word"] + 4 * b)
            for q in items
            if q["order"] == (q["unit"] // 4) % 2
        )
    return out


def test(names):
    return make(SEED + 2, TOPICS, TEST, names)


def config():
    return {
        "script": checksum(SCRIPT),
        "generator": checksum(previous.SCRIPT),
        "held": read(previous.READY)["digest"],
        "names": read(source.READY)["digest"],
        "tokenizer": previous.data.config(),
    }


def check_pairs(qs, seq, calibration):
    if len(seq) != N or len(qs) != N or len(set(map(tuple, seq))) != N:
        raise ValueError("Repeated comparison")
    for i, (q, x) in enumerate(zip(qs, seq, strict=True)):
        if (
            x[:2] != [1, 17]
            or not 8 < len(x) < 488
            or any(type(k) != int or not 0 <= k < 131072 for k in x)
        ):
            raise ValueError("Changed history encoding")
        y = seq[i ^ 1]
        if len(y) != len(x) or sum(a != b for a, b in zip(x, y, strict=True)) not in (
            1,
            2,
        ):
            raise ValueError("Unmatched observation")
        if (
            q["above"] != i % 2
            or q["side"] != i // 2 % 2
            or qs[i ^ 1]["user"].splitlines()[0] != q["user"].splitlines()[0]
            or qs[i ^ 2]["user"].splitlines()[1:] != q["user"].splitlines()[1:]
            or q["gold"].split()[0] != ("YES" if q["above"] != q["side"] else "NO")
            or any(
                qs[i ^ mask][k] != q[k]
                for k in ("word", "order", "unit", "topic")
                for mask in (1, 2, 3)
            )
        ):
            raise ValueError("Unmatched condition pair")
        if not calibration and (
            q["gold"] != qs[i ^ 16]["gold"]
            or sorted(q["user"].splitlines()) != sorted(qs[i ^ 16]["user"].splitlines())
        ):
            raise ValueError("Unmatched observation order")


def validate(doc):
    if (
        len(doc["names"]) != 24
        or set(doc["names"]) & excluded()
        or {v for pair in TEST[1:] for v in pair} & {v for pair in TRAIN for v in pair}
    ):
        raise ValueError("Unsealed names or wording")
    train = training(source.checked()["names"])
    held = test(doc["names"])
    if (
        doc["cases"] != digest([train, held])
        or len(doc["cutoff"]) != N
        or any(
            type(p) != int or not 5 <= p < len(x) - 3
            for p, x in zip(doc["cutoff"], doc["train"], strict=True)
        )
    ):
        raise ValueError("Changed cases or locations")
    check_pairs(train, doc["train"], True)
    check_pairs(held, doc["prompts"], False)
    keys = set(map(tuple, doc["train"] + doc["prompts"]))
    if len(keys) != 2 * N or any(
        keys & set(map(tuple, m.checked()["prompts"]))
        for m in (previous, previous.previous, source, previous.data)
    ):
        raise ValueError("Overlapping histories")
    return doc


@cache
def checked(file=READY):
    return validate(STORE.load(file, config()))


@cache
def exam():
    return test(checked()["names"])


@cache
def examples():
    checked()
    return training(source.checked()["names"])


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        d.c.s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    names = selector.select(tok)
    train, held = training(source.checked()["names"]), test(names)
    doc = {
        "names": names,
        "cases": digest([train, held]),
        "train": [],
        "prompts": [],
        "cutoff": [],
    }
    for label, items in (("train", train), ("prompts", held)):
        for q in items:
            x, y = d.c.s.base.transfer.encode(tok, q)
            if tok.decode(y[:-1]).strip() != q["gold"] or len(x) + len(y) >= 488:
                raise ValueError("Invalid answer encoding")
            doc[label].append(x)
            if label == "train":
                cue = tok.encode(
                    " " + q["user"].splitlines()[0][-4:] + "\n",
                    add_special_tokens=False,
                )
                hits = [j + 1 for j in range(len(x)) if x[j : j + len(cue)] == cue]
                if len(hits) != 1 or len(cue) != 5:
                    raise ValueError("Missing cutoff position")
                doc["cutoff"].append(hits[0])
    ROOT.mkdir(exist_ok=True, parents=True)
    validate(doc)
    STORE.save(READY, config(), doc, checked)
    print("Verified disjoint condition panels", N, N, flush=True)


def job():
    from campaign import Work

    return Work(
        "condition-panel",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--condition-panel"),
        (previous.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) != 1:
            raise ValueError("No arguments required")
        prepare()
