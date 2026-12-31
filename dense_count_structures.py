"""Separate unseen logical structures from letter or clause reordering."""

import itertools
import random
from functools import cache
from pathlib import Path

import dense_count_cross as h
from binding_portable import checksum

x, c = h.x, h.c
ROOT = h.ROOT / "structures"
READY = ROOT / "panel.json"
SOURCE = Path(__file__)
FIT = (1, 3, 5, 6, 9, 11, 14, 16)
TEST = (2, 4, 7, 10, 13, 15)
OLD = (0, 12, 17)
COPY = "Copy the first letter in the final list. Answer with one letter."


def canonical(rows):
    # Represent each candidate by a three-bit vector. Sorting removes letter identity.
    return min(
        tuple(
            sorted(
                sum(((row >> i) & 1) << j for j, row in enumerate(order))
                for i in range(4)
            )
        )
        for order in itertools.permutations(rows)
    )


@cache
def structures():
    sig = sorted(
        {
            canonical(rows)
            for rows in itertools.product(range(1, 15), repeat=3)
            if sum(sum(row >> i & 1 for row in rows) < 2 for i in range(4)) == 2
        }
    )
    original = {
        signature(q)
        for source in (x.puzzles(), h.transfer(False), h.transfer(True))
        for q, _ in source
    }
    if (
        len(sig) != 18
        or {sig[j] for j in OLD} != original
        or len(set(OLD + FIT + TEST)) != 17
    ):
        raise ValueError("Unexpected logical classes")
    return tuple(sig)


def statements(q):
    for line in q["user"].splitlines()[1:5]:
        names = line.split("[")[1].split("]")[0].split(", ")
        if (
            not set(names) < set(x.LETTERS)
            or len(set(names)) != len(names)
            or not names
        ):
            raise ValueError("Invalid statement")
        yield sum(
            1 << j
            for j, v in enumerate(x.LETTERS)
            if (v in names) == ("outside" not in line)
        )


def signature(q):
    return canonical(tuple(statements(q))[:3])


def counts(q):
    rows = tuple(statements(q))
    return [sum((m >> i) & 1 for m in rows) for i in range(4)]


def group(sig, pair, rng):
    low = [k for k in sig if k.bit_count() <= 1]
    high = [k for k in sig if k.bit_count() > 1]
    a, b = pair
    u, v = sorted(set(x.LETTERS) - set(pair))
    rng.shuffle(low)
    rng.shuffle(high)
    values = dict(zip((a, b, u, v), low + high, strict=True))
    rows = [{name for name in x.LETTERS if values[name] >> j & 1} for j in range(3)]
    rng.shuffle(rows)
    poles = [rng.randrange(2) for _ in rows]
    final = [name for name in (a, b) if (values[name] == 0) == (name == a)]
    loc = rng.randrange(len(final) + 1)
    for complement in (0, 1):
        lines = [
            "One of A, B, C, D holds a key. Exactly one of these four statements is true."
        ]
        for row, flag in zip(rows, poles, strict=True):
            positive = flag ^ complement
            names = [name for name in x.LETTERS if (name in row) == positive]
            rng.shuffle(names)
            verb = "in" if positive else "outside"
            lines.append(f"The holder is {verb} the group [{', '.join(names)}].")
        for other in (u, v):
            names = final.copy()
            names.insert(loc, other)
            for flip, verb in enumerate(("in", "outside")):
                user = "\n".join(
                    [
                        *lines,
                        f"The holder is {verb} the group [{', '.join(names)}].",
                        "Who holds the key? Answer with one letter.",
                    ]
                )
                q = {
                    "user": user,
                    "system": "Solve the puzzle. Reply with just A, B, C or D.",
                    "gold": pair[flip],
                }
                scores = counts(q)
                if (
                    signature(q) != sig
                    or scores.count(1) != 1
                    or scores.index(1) != x.LETTERS.index(pair[flip])
                ):
                    raise ValueError("Inconsistent generated task")
                yield q, scores


def panel(indices):
    rng = random.Random(31590 + indices[0])
    for idx in indices:
        pairs = list(itertools.combinations(x.LETTERS, 2))
        if indices == TEST:
            pairs.extend([("A", "C"), ("B", "D")])
        for pair in pairs:
            pair = list(pair)
            if rng.randrange(2):
                pair.reverse()
            yield from group(structures()[idx], pair, rng)


@cache
def cases():
    train, test = list(panel(FIT)), list(panel(TEST))
    copy = []
    for q, _ in test[:]:
        # Use the positive final list only. The task is literal reading.
        last = q["user"].splitlines()[4]
        if "outside" in last:
            continue
        user = q["user"].rsplit("\n", 1)[0] + "\n" + COPY
        copy.append(({**q, "user": user, "gold": last.split("[")[1][0]}, None))
    data = train + test + copy
    if (
        list(map(len, (train, test, copy))) != [384, 384, 192]
        or len({q["user"] for q, _ in data}) != 960
    ):
        raise ValueError("Repeated material")
    return data


def config():
    return {
        "code": checksum(SOURCE),
        "previous": h.config(),
        "panel": h.digest(cases()),
    }


def validate(data):
    if (
        len(data) != 960
        or len(set(map(tuple, data))) != len(data)
        or not all(
            4 < len(z) <= 512
            and z[0] == 1
            and z[-4:] == [34, 35, 6566, 1058]
            and all(type(k) == int and k in range(131072) for k in z)
            for z in data
        )
    ):
        raise ValueError("Invalid inputs")
    for j in range(0, 768, 2):
        k = x.e.changed(data[j], data[j + 1])
        if (data[j][k], data[j + 1][k]) != (1294, 7805) or x.e.changed(
            data[j], data[j ^ 2]
        ) == k:
            raise ValueError("Unmatched counterfactual")
    return data


def checked(file=READY):
    return validate(c.load(file, config()))


def inputs():
    data = [*checked(), *c.d.inputs()[512:]]
    if len(data) != h.prior.N:
        raise ValueError("Lost guards")
    return data


def run():
    from transformers import AutoTokenizer

    if READY.exists():
        return checked()
    tok = AutoTokenizer.from_pretrained(
        x.e.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    data = []
    for q, _ in cases():
        ids, gold = x.e.base.transfer.encode(tok, q)
        if gold != [x.CODES[x.LETTERS.index(q["gold"])], tok.eos_token_id]:
            raise ValueError("Answer token changed")
        data.append(ids)
    ROOT.mkdir(parents=True, exist_ok=True)
    c.save(READY, config(), validate(data), checked)
    print("Verified structural split", len(inputs()), flush=True)


if __name__ == "__main__":
    run()
