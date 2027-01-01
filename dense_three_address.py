"""Hold records fixed, change one requested name and require the matching number."""

import random
import re
from functools import cache
from pathlib import Path

import dense_three_digit_path as paths
from binding_portable import checksum
from skills_probe import digest
from width_study import read

s = paths.tr.commands.p.s
ROOT = paths.ROOT / "address"
READY = ROOT / "queries.json"
SCRIPT = Path(__file__)
SEED = 928221
FAMILIES = 24
FIRST = 12
PATTERN = re.compile(
    r"([A-Za-z]+) exhibit\. Sample month (\d{4}-\d\d)\. Catalog card (\d{3})\."
)


def examples():
    rng = random.Random(SEED)
    count = 0
    for row in s.panel():
        if row["step"] != "both" or not row["above"]:
            continue
        subject = row["index"]
        parts = row["user"].splitlines()
        cards = [PATTERN.fullmatch(a).groups() for a in parts[1:4]]
        names = [n for n, _, _ in cards]
        if (
            len(set(names)) != 3
            or names[2] != s.NAMES[subject]
            or any((s.NAMES.index(n) < FIRST) != (subject < FIRST) for n in names)
        ):
            raise ValueError("Names overlap")
        month = cards[2][1]
        # Sample each column without replacement so any wrong source can be identified.
        cols = [rng.sample(range(int(k == 0), 10), 3) for k in range(3)]
        values = ["".join(map(str, x)) for x in zip(*cols, strict=True)]
        if row["contrast"]:
            names = names[1:] + names[:1]
        records = [
            f"{name} exhibit. Sample month {month}. Catalog card {value}."
            for name, value in zip(names, values, strict=True)
        ]
        for pos, name in enumerate(names):
            question = parts[0].replace(s.NAMES[subject], name)
            prompt = "\n".join([question, *records, *parts[4:]])
            count += 1
            yield {**row, "user": prompt}, pos, values
    if count != FAMILIES * 6:
        raise ValueError("Changed input set")


@cache
def config():
    return {
        "script": checksum(SCRIPT),
        "stimuli": digest(list(examples())),
        "tokenizer": checksum(s.tokenizer_path() / "tokenizer.json"),
        "source": read(s.READY)["digest"],
        "seed": SEED,
    }


def validate(rows):
    if len(rows) != FAMILIES * 6 or len({tuple(v) for v in rows}) != len(rows):
        raise ValueError("Missing independent prompts")
    for i, (seq, (q, pos, values)) in enumerate(zip(rows, examples(), strict=True)):
        if (
            i // 6 != q["index"]
            or pos != i % 3
            or q["contrast"] != bool(i // 3 % 2)
            or len(seq) >= 488
            or seq[:2] != [1, 17]
            or any(not 0 <= v < 131072 for v in seq)
        ):
            raise ValueError("Bad address order")
        groups = paths.card_positions(seq)
        ends = [g[2] + 2 for g in groups[:3]]
        if ends[1] - ends[0] != 21 or ends[2] - ends[1] != 21 or ends[0] < 21:
            raise ValueError("Changed record spacing")
        for inds, num in zip(groups[:3], values, strict=True):
            if [seq[k] - paths.DIGIT for k in inds] != list(map(int, num)):
                raise ValueError("Wrong digit spans")
        if pos == 2:
            a, b, c = rows[i - 2 : i + 1]
            changed = s.changed(a, b)
            if (
                changed >= ends[0] - 21
                or s.changed(a, c) != changed
                or s.changed(b, c) != changed
            ):
                raise ValueError("Expected one changed name before the records")
    return rows


def checked(file=READY):
    return validate(paths.j.c.load(file, config()))


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    rows = []
    for q, pos, values in examples():
        seq, label = s.base.transfer.encode(tok, q)
        prefix = tok.encode(" " + q["gold"] + " ", add_special_tokens=False)
        if prefix != [label[0], 1032] or label[-1] != 2:
            raise ValueError("Wrong verdict prefix")
        rows.append(seq)
    validate(rows)
    ROOT.mkdir(parents=True, exist_ok=True)
    paths.j.c.save(READY, config(), rows, checked)
    print("Verified one-name triples", len(rows) // 3, flush=True)


def job():
    from campaign import Work

    return Work(
        "address-pairs",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--three-address"),
        (s.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
