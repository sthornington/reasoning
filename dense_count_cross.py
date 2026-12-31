"""Held-out clause orders and previously unseen relations for a one-pass count edit."""

import itertools
from pathlib import Path

import dense_context_trial as prior
from binding_portable import checksum
from skills_probe import digest

x = prior.x
c = prior.t.c
ROOT = x.ROOT / "count"
READY = ROOT / "inputs.json"
SIZES = (384, 384, 192, 256)
PANELS = ("cross", "new", "fit")
PARENTS = (prior.REPAIR, prior.DRIFT)


def transfer(new):
    for order in (0, 1):
        for a, b, u, v in itertools.permutations(x.LETTERS):
            for high in (0, 1):
                if new:
                    # First-clue truth sets are C, {A or C,D}, then {B,C,D} or D.
                    before = [
                        (False, a + b + v),
                        (True, (a if high else u) + v),
                        (not high, a if high else v),
                    ]
                else:
                    before = [
                        (True, u + v),
                        (not high, a if high else u),
                        (bool(high), a + u + v if high else a + b + u),
                    ]
                if order:
                    before.reverse()
                truth = [
                    sum((who in group) == positive for positive, group in before)
                    for who in (a, b, u, v)
                ]
                if truth != [
                    high,
                    high,
                    2 + (high and not new),
                    2 + (high and not new),
                ]:
                    raise ValueError("Unregistered relation")
                for other in (u, v):
                    for flip in (0, 1):
                        last = other + a if not order else a + other
                        claims = [*before, (not flip, last)]
                        scores = [
                            sum(
                                (who in group) == positive for positive, group in claims
                            )
                            for who in x.LETTERS
                        ]
                        right = b if high ^ flip else a
                        if scores.count(1) != 1 or x.LETTERS[scores.index(1)] != right:
                            raise ValueError("Wrong key")
                        lines = [
                            "One of A, B, C, D holds a key. Exactly one of these four statements is true."
                        ]
                        for positive, group in claims:
                            verb = "in" if positive else "outside"
                            lines.append(
                                f"The holder is {verb} the group [{', '.join(group)}]."
                            )
                        lines.append("Who holds the key? Answer with one letter.")
                        yield (
                            {
                                "system": "Solve the puzzle. Reply with just A, B, C or D.",
                                "user": "\n".join(lines),
                                "gold": right,
                            },
                            [x.LETTERS.index(a), x.LETTERS.index(b), scores],
                        )


def cases():
    source = list(x.puzzles())
    held = [*transfer(False), *transfer(True)]
    if len(held) != 768 or len({q["user"] for q, _ in source + held}) != 1152:
        raise ValueError("Repeated test")
    for i, ((a, y), (b, z)) in enumerate(zip(source, held[:384], strict=True)):
        p, r = a["user"].splitlines(), b["user"].splitlines()
        if (
            y != z
            or a["gold"] != b["gold"]
            or p[:4] != r[:4]
            or p[4] == r[4]
            or p[5:] != r[5:]
        ):
            raise ValueError(f"Ordering error {i}")
    return [*held, *source[:192]]


def config():
    return {
        "code": checksum(Path(__file__)),
        "original": x.config(),
        "questions": digest(cases()),
        "check": c.d.PIN,
    }


def validate(data):
    if (
        len(data) != 768
        or len({tuple(v) for v in data}) != 768
        or not all(
            4 < len(z) <= 512
            and z[0] == 1
            and z[-4:] == [34, 35, 6566, 1058]
            and all(type(k) == int and k in range(131072) for k in z)
            for z in data
        )
    ):
        raise ValueError("Invalid new inputs")
    for i in range(0, len(data), 8):
        if len({len(x) for x in data[i : i + 8]}) != 1:
            raise ValueError("Different token counts")
        for j in (i, i + 2, i + 4, i + 6):
            k = x.e.changed(data[j], data[j + 1])
            if (data[j][k], data[j + 1][k]) != (1294, 7805):
                raise ValueError("Invalid polarity")
            if k == x.e.changed(data[j], data[j ^ 2]):
                raise ValueError("Wrong distractor")
    return data


def checked(file=READY):
    return validate(c.load(file, config()))


def inputs():
    rows = [*checked(), *x.checked()[:192], *c.d.inputs()[512:]]
    if len(rows) != prior.N or sum(SIZES) != prior.N:
        raise ValueError("Incomplete guard")
    return rows


def run():
    from transformers import AutoTokenizer

    if READY.exists():
        return checked()
    tok = AutoTokenizer.from_pretrained(
        x.e.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    data = []
    for q, _ in cases():
        ids, target = x.e.base.transfer.encode(tok, q)
        if target != [x.CODES[x.LETTERS.index(q["gold"])], tok.eos_token_id]:
            raise ValueError("Invalid letter")
        data.append(ids)
    if data[768:] != x.checked()[:192]:
        raise ValueError("Template drift")
    ROOT.mkdir(exist_ok=True, parents=True)
    c.save(READY, config(), validate(data[:768]), checked)
    print("Checked transfer inputs", len(inputs()), flush=True)


if __name__ == "__main__":
    run()
