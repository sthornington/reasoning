"""Hold the answer fixed across representations and vary subtraction by one digit."""

import random
import sys
from functools import cache
from itertools import product
from pathlib import Path

import dense_three_boundary_cases as base
import dense_three_boundary_teacher as teacher
import dense_three_cutoff_fit as fit
import dense_three_preference_cases as prior
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = fit.ROOT / "stock"
READY, DEST = ROOT / "panel.json", ROOT / "teacher.json"
SEED = 66310923
PARCEL, SHELF, ZERO, SUBTRACT, LESS, MORE = KINDS = (
    "parcel",
    "shelf",
    "zero",
    "subtract",
    "less",
    "more",
)
EQUIVALENT = KINDS[:4]
COUNT = 384
N = COUNT * len(KINDS)
s, t = base.s, base.t


@cache
def questions():
    rng = random.Random(SEED)
    result = []
    identifiers = rng.sample([f"{k}{i}" for k in "GJKLQTV" for i in range(10, 99)], 8)
    for world in range(8):
        # Vary only the final digit of paired names, and keep every amount two digits.
        a, b = rng.sample(range(10), 2)
        names = [identifiers[world] + str(j) for j in (a, b)]
        unit = rng.randrange(3, 6) * 10
        x, y = rng.sample(range(2, 5), 2)
        low = (unit + x, unit + y)
        jump = 4
        cuts = (min(low) - 1, max(low) + rng.choice([1, 2]), max(low) + jump + 1)
        removed = rng.randrange(21, 27)
        for query, left, right, limit, direction in product(
            range(2), range(2), range(2), range(3), range(2)
        ):
            heights = left, right
            amounts = [v + jump * h for v, h in zip(low, heights, strict=True)]
            threshold = cuts[limit]
            op = "at least" if direction else "less than"
            for kind in KINDS:
                gross = kind in (SUBTRACT, LESS, MORE)
                shown = [v + removed * int(gross) for v in amounts]
                subtract = {
                    SUBTRACT: removed,
                    LESS: removed - 10,
                    MORE: removed + 10,
                }.get(kind, 0)
                if kind == PARCEL:
                    body = (
                        f"Parcel {names[0]} weighs {shown[0]} kg. Parcel {names[1]} weighs {shown[1]} kg. "
                        f"Does parcel {names[query]} weigh {op} {threshold} kg?"
                    )
                elif kind == SHELF:
                    body = (
                        f"Shelf {names[0]} holds {shown[0]} parts. Shelf {names[1]} holds {shown[1]} parts. "
                        f"Are there {op} {threshold} parts on shelf {names[query]}?"
                    )
                else:
                    body = (
                        f"Shelf {names[0]} held {shown[0]} parts. Shelf {names[1]} held {shown[1]} parts. "
                        f"A worker removed {subtract} parts from each shelf. "
                        f"Are there {op} {threshold} parts left on shelf {names[query]}?"
                    )
                net = shown[query] - subtract
                state = net >= threshold
                want = {LESS: True, MORE: False}.get(
                    kind, (True, bool(heights[query]), False)[limit]
                )
                if state != want or min(shown) <= subtract or max(shown) > 99:
                    raise ValueError("Invalid comparison")
                answer = "YES" if state == bool(direction) else "NO"
                text = (
                    body
                    + " Reply with YES for yes or NO for no. Give only that answer."
                )
                result.append(
                    base.Case(
                        kind,
                        world,
                        query,
                        left,
                        right,
                        limit,
                        direction,
                        "word",
                        text,
                        answer,
                    )
                )
    if (
        len(result) != N
        or len({q.prompt for q in result}) != N
        or len({q.uid for q in result}) != N
    ):
        raise ValueError("Repeated subtraction case")
    rng.shuffle(result)
    return result


def validate(qs, ids):
    if len(qs) != N or len(ids) != N or len(set(map(tuple, ids))) != N:
        raise ValueError("Unmatched records")
    index = {q.uid: (q, row) for q, row in zip(qs, ids, strict=True)}

    def single(a, b):
        return len(a) == len(b) and sum(i != j for i, j in zip(a, b, strict=True)) == 1

    for q, row in zip(qs, ids, strict=True):
        if row[:2] != [1, 17] or len(row) >= 488 or min(row) < 0 or max(row) >= 131072:
            raise ValueError("Bad input")
        if not single(row, index[q._replace(query=1 - q.query).uid][1]):
            raise ValueError("Unmatched request")
        if q.kind == SUBTRACT:
            for k in EQUIVALENT:
                if index[q._replace(kind=k).uid][0].answer != q.answer:
                    raise ValueError("Changed equivalent answer")
            less, more = (index[q._replace(kind=k).uid] for k in (LESS, MORE))
            if less[0].answer == more[0].answer or not all(
                single(a, b)
                for a, b in ((row, less[1]), (less[1], more[1]), (row, more[1]))
            ):
                raise ValueError("Unmatched removal control")
    return ids


def config():
    return {
        "driver": checksum(SCRIPT),
        "seed": SEED,
        "cases": digest(questions()),
        "freeze": read(fit.READY)["digest"],
        "previous": read(prior.READY)["digest"],
        "encoder": checksum(Path(base.prior.data.span.c.s.base.transfer.__file__)),
        "tokenizer": base.config()["tokenizer"],
    }


@cache
def checked(file=READY):
    seq = validate(questions(), t.j.c.load(file, config()))
    seen = set(map(tuple, seq))
    for panel in (base, fit.teacher.data.inputs(), prior.prior.panel(), prior.panel()):
        if seen.intersection(map(tuple, panel.checked())):
            raise ValueError("Previously used test input")
    return seq


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    fit.checked()
    enc = base.prior.data.span.c.s
    tok = AutoTokenizer.from_pretrained(
        enc.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )

    def encode(q):
        return enc.base.transfer.encode(
            tok, {"user": q.prompt, "system": s.SYSTEM, "gold": q.answer}
        )[0]

    qs = questions()
    ids = [encode(q) for q in qs]
    if any(
        x != encode(q._replace(answer="unused")) for q, x in zip(qs, ids, strict=True)
    ):
        raise ValueError("Answer leakage")
    ROOT.mkdir(exist_ok=True, parents=True)
    t.j.c.save(READY, config(), ids, checked)
    print("Verified paired removal controls", N, flush=True)


@cache
def reference():
    z = isolated(teacher)
    z.SCRIPT, z.DEST, z.cases = SCRIPT, DEST, sys.modules[__name__]
    return z.reference()


def job():
    from campaign import Work

    return Work(
        "stock-cases",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--stock-cases"),
        (fit.READY, prior.READY),
    )


def reference_job():
    from campaign import Work

    return Work(
        "stock-teacher",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "reference"),
        (READY, prior.DEST),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["reference"]:
            reference().run()
        elif not sys.argv[1:]:
            prepare()
        else:
            raise ValueError("Unknown arithmetic operation")
