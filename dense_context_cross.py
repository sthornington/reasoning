"""Change one list polarity or one exhibit name, holding token positions fixed."""

import itertools
import random
from pathlib import Path

import dense_common_gain as gain
import dense_evidence_states as e
from binding_portable import checksum
from skills_probe import digest

ROOT = gain.ROOT / "factorial"
READY = ROOT / "prompts.json"
LETTERS = "ABCD"
CODES = (1349, 1398, 1359, 1407)
TARGETS = (*CODES, *gain.tab.ACTIONS.values())
LOGIC, CARDS = 384, 576


def puzzles():
    for order in range(2):
        for a, b, c, d in itertools.permutations(LETTERS):
            for high in (0, 1):
                statements = [
                    (True, c + d),
                    (not high, a if high else c),
                    (bool(high), a + c + d if high else a + b + c),
                ]
                if order:
                    statements = statements[::-1]
                for other in (c, d):
                    for flip in (0, 1):
                        all_four = [
                            *statements,
                            (not flip, other + a if order else a + other),
                        ]
                        scores = [
                            sum((x in names) == inside for inside, names in all_four)
                            for x in LETTERS
                        ]
                        gold = b if high ^ flip else a
                        if scores.count(1) != 1 or scores[LETTERS.index(gold)] != 1:
                            raise ValueError("Ambiguous answer")
                        lines = [
                            "One of A, B, C, D holds a key. Exactly one of these four statements is true."
                        ]
                        for inside, names in all_four:
                            verb = "in" if inside else "outside"
                            lines.append(
                                f"The holder is {verb} the group [{', '.join(names)}]."
                            )
                        lines.append("Who holds the key? Answer with one letter.")
                        yield (
                            {
                                "system": "Solve the puzzle. Reply with just A, B, C or D.",
                                "user": "\n".join(lines),
                                "gold": gold,
                            },
                            [LETTERS.index(a), LETTERS.index(b), scores],
                        )


def cards():
    rng = random.Random(529633)
    for idx, name in enumerate(e.NAMES):
        other, wrong, extra = rng.sample([x for x in e.NAMES if x != name], 3)
        year = 1999 + idx
        date, aside, off = [f"{year}-{m:02}" for m in rng.sample(range(1, 13), 3)]
        number, second, record = rng.sample(range(100, 1000), 3)
        threshold = rng.randint(63, 76)
        for op in ("at least", "less than"):
            for obs in (False, True):
                for slot in (0, 1):
                    for who in (name, wrong, extra):
                        lines = [
                            f"Exhibit {name}. Is the largest global earthquake magnitude in its sample month {op} {threshold / 10:.1f}?",
                            f"{who} exhibit. Sample month {date}. Catalog card {number}.",
                            f"{other} exhibit. Sample month {aside}. Catalog card {second}.",
                        ]
                        if slot:
                            lines[1], lines[2] = lines[2], lines[1]
                        if obs:
                            lines.append(
                                f"USGS {off}. Maximum magnitude {(threshold + (-1) ** idx) / 10:.1f}. Event ex{record}."
                            )
                        lines.append("Lookups remaining: 2. Next action?")
                        yield (
                            {
                                "system": e.base.source.e.SYSTEM,
                                "user": "\n".join(lines),
                                "gold": "WEB" if who == name else "FACT",
                            },
                            [slot, obs],
                        )


def cases():
    return [*puzzles(), *cards()]


def config():
    return {
        "source": checksum(Path(__file__)),
        "encode": checksum(Path(e.base.transfer.__file__)),
        "panel": digest(cases()),
        "targets": list(TARGETS),
    }


def validate(data):
    if (
        len(data) != LOGIC + CARDS
        or len(set(map(tuple, data))) != len(data)
        or not all(
            4 < len(z) <= 512
            and z[0] == 1
            and z[-4:] == [34, 35, 6566, 1058]
            and all(type(v) == int and v in range(131072) for v in z)
            for z in data
        )
    ):
        raise ValueError("Bad independent prompts")
    for i in range(0, LOGIC, 8):
        if len({len(x) for x in data[i : i + 8]}) != 1:
            raise ValueError("Unmatched context length")
        edits = set()
        for j in range(i, i + 8, 2):
            a, b = data[j : j + 2]
            k = e.changed(a, b)
            if (a[k], b[k]) != (1294, 7805):
                raise ValueError("Wrong polarity")
            edits.add(k)
        if len(edits) != 1:
            raise ValueError("Moved final clue")
        for j in (0, 1, 4, 5):
            if e.changed(data[i + j], data[i + j + 2]) in edits:
                raise ValueError("Distractor changed polarity")
    for i in range(LOGIC, len(data), 3):
        a, b, c = data[i : i + 3]
        if len({e.changed(a, b), e.changed(b, c), e.changed(a, c)}) != 1:
            raise ValueError("Unmatched name positions")
    return data


def checked(file=READY):
    return validate(gain.t.c.load(file, config()))


def run():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        e.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    expected = dict(zip(LETTERS, CODES, strict=True)) | gain.tab.ACTIONS
    data = []
    for q, _ in cases():
        ids, target = e.base.transfer.encode(tok, q)
        if target[0] != expected[q["gold"]] or target[-1] != tok.eos_token_id:
            raise ValueError("Changed target")
        data.append(ids)
    ROOT.mkdir(parents=True, exist_ok=True)
    gain.t.c.save(READY, config(), validate(data), checked)
    print("Verified", len(data), "controlled inputs", flush=True)


if __name__ == "__main__":
    run()
