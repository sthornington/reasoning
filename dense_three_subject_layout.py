"""Swap the fields on each card while preserving every prompt token count."""

import sys
from functools import cache
from pathlib import Path

import dense_three_subject_fit as f
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
d = f.d
data = d.panel.data
ROOT = f.ROOT / "fields"
READY = ROOT / "panel.json"
N = 2 * d.HELD


def swap(q):
    lines = q["user"].splitlines()
    count = 0
    for i, line in enumerate(lines):
        if ". Sample month " not in line:
            continue
        name, month, card = line.removesuffix(".").split(". ")
        if (
            not line.endswith(".")
            or not name
            or not month.startswith("Sample month ")
            or not card.startswith("Catalog card ")
        ):
            raise ValueError("Unrecognized card")
        lines[i] = f"{name}. {card}. {month}."
        count += 1
    if count != 2:
        raise ValueError("Missing matched cards")
    return dict(q, user="\n".join(lines))


@cache
def source():
    return data.questions(data.checked()["names"]) + d.panel.exam()


@cache
def exam():
    return [swap(q) for q in source()]


@cache
def before():
    seq = d.inputs()
    return [v[2:] for v in seq[-d.HELD :] + seq[d.TRAIN : d.TRAIN + d.HELD]]


def config():
    return {
        "script": checksum(SCRIPT),
        "initial": read(data.READY)["digest"],
        "reordered": read(d.panel.READY)["digest"],
        "encoder": data.config(),
        "design": checksum(f.SCRIPT),
    }


def paired(x, y):
    if x == y or sorted(x) != sorted(y):
        raise ValueError("Field order changed content or failed to move")


def validate(doc):
    prompts = doc["prompts"]
    if (
        len(prompts) != N
        or len(set(map(tuple, prompts))) != N
        or doc["questions"] != digest(exam())
        or not set(map(tuple, prompts)).isdisjoint(map(tuple, before()))
    ):
        raise ValueError("Missing or repeated layouts")
    for x, y in zip(before(), prompts, strict=True):
        paired(x, y)
    data.factorial(prompts)
    return doc


@cache
def checked(file=READY):
    return validate(f.STORE.load(file, config()))


@cache
def inputs():
    return [[0, 0, *x] for x in checked()["prompts"]]


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    s = data.d.c.s
    tok = AutoTokenizer.from_pretrained(
        s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    prompts = []
    for a, b, ref in zip(source(), exam(), before(), strict=True):
        x, u = s.base.transfer.encode(tok, a)
        y, v = s.base.transfer.encode(tok, b)
        if x != ref or u != v or a["gold"] != b["gold"]:
            raise ValueError("Re-encoding or answer mismatch")
        paired(x, y)
        prompts.append(y)
    doc = {"prompts": prompts, "questions": digest(exam())}
    validate(doc)
    ROOT.mkdir(parents=True, exist_ok=True)
    f.STORE.save(READY, config(), doc, checked)
    print("Verified field swaps", len(prompts), flush=True)


def job():
    from campaign import Work

    return Work(
        "subject-map-fields",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--subject-fields"),
        (d.panel.READY, f.marker(f.CUTS[0])),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) != 1:
            raise ValueError("Unexpected arguments")
        prepare()
