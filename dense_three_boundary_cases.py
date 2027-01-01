"""Cross the queried record with target, distractor and threshold interventions."""

import random
from functools import cache
from itertools import product
from pathlib import Path
from typing import NamedTuple

import dense_three_offset_trial as prior
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = prior.ROOT / "boundary"
READY = ROOT / "inputs.json"
SEED = 57693149
FAMILIES = ("parcel", "inventory")
s, t = prior.data.panel.s, prior.t
N = len(FAMILIES) * 8 * 2**4 * 3 * len(s.CODES)
BITS = (0, 1)


class Case(NamedTuple):
    kind: str
    world: int
    query: int
    left: int
    right: int
    limit: int
    direction: int
    code: str
    prompt: str
    answer: str

    @property
    def uid(self):
        return self[:8]


@cache
def questions():
    rng = random.Random(SEED)
    worlds = list(product(FAMILIES, range(8)))
    # Both identifiers differ by a single digit, including inside the question.
    tags = rng.sample([f"{c}{i}" for c in "AMUWYZ" for i in range(1, 10)], len(worlds))
    out = []
    for (kind, world), tag in zip(worlds, tags, strict=True):
        names = [tag + str(v) for v in rng.sample(range(10), 2)]
        base = rng.randrange(4, 9) * 10
        jump = rng.randrange(3, 8)
        starts = [base + d for d in rng.sample(range(10 - jump), 2)]
        removed = rng.randrange(11, 26) if kind == "inventory" else 0
        low = [x - removed for x in starts]
        # Both records must straddle the middle cutoff. Extremes are controls.
        if max(low) >= min(low) + jump:
            starts[1] = starts[0] + (1 if starts[0] + jump < base + 9 else -1)
            low[1] = starts[1] - removed
        cuts = (
            min(low) - rng.randrange(1, 5),
            rng.randrange(max(low) + 1, min(low) + jump + 1),
            max(low) + jump + rng.randrange(1, 5),
        )
        for query, a, b, lim, direction, code in product(
            BITS, BITS, BITS, range(3), BITS, s.CODES
        ):
            amounts = [starts[0] + a * jump, starts[1] + b * jump]
            op = "at least" if direction else "less than"
            if kind == "parcel":
                text = (
                    f"Parcel {names[0]} weighs {amounts[0]} kg. "
                    f"Parcel {names[1]} weighs {amounts[1]} kg. "
                    f"Does parcel {names[query]} weigh {op} {cuts[lim]} kg?"
                )
            else:
                text = (
                    f"Shelf {names[0]} held {amounts[0]} parts. "
                    f"Shelf {names[1]} held {amounts[1]} parts. "
                    f"A worker removed {removed} parts from each shelf. "
                    f"Are there {op} {cuts[lim]} parts left on shelf {names[query]}?"
                )
            yes, no = s.CODES[code]
            text += f" Reply with {yes} for yes or {no} for no. Give only that answer."
            above = amounts[query] - removed >= cuts[lim]
            if above != (True, bool((a, b)[query]), False)[lim]:
                raise ValueError("Unbalanced threshold")
            answer = yes if above == bool(direction) else no
            out.append(
                Case(kind, world, query, a, b, lim, direction, code, text, answer)
            )
    if (
        len(out) != N
        or len({v.uid for v in out}) != N
        or len({v.prompt for v in out}) != N
    ):
        raise ValueError("Duplicate boundary case")
    rng.shuffle(out)
    return out


def matched(q, field):
    other = q._replace(**{field: 1 - getattr(q, field)})
    return other.uid


def verify(qs, ids):
    index = {q.uid: (q, x) for q, x in zip(qs, ids, strict=True)}
    if len(index) != N or len(set(map(tuple, ids))) != N:
        raise ValueError("Duplicated control")
    for q, x in zip(qs, ids, strict=True):
        if x[:2] != [1, 17] or not 4 < len(x) < 488 or min(x) < 0 or max(x) >= 131072:
            raise ValueError("Invalid prompt tokens")
        for field in ("query", "left", "right"):
            other, y = index[matched(q, field)]
            flip = q.limit == 1 and (
                (q.left != q.right)
                if field == "query"
                else field == ("left", "right")[q.query]
            )
            if (other.answer != q.answer) != flip or sum(
                a != b for a, b in zip(x, y, strict=True)
            ) != 1:
                raise ValueError("Unmatched single-token change")


def config():
    return {
        "script": checksum(SCRIPT),
        "seed": SEED,
        "prompts": digest(questions()),
        "prior": read(prior.data.READY)["digest"],
        "tokenizer": prior.data.config()["tokenizer"],
    }


@cache
def checked(file=READY):
    ids = t.j.c.load(file, config())
    verify(questions(), ids)
    earlier = prior.data.checked()
    for old in (prior.logic.inputs(), *earlier.values()):
        if set(map(tuple, ids)).intersection(map(tuple, old)):
            raise ValueError("Previously exposed prompt")
    return ids


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    s1 = prior.data.span.c.s
    tok = AutoTokenizer.from_pretrained(
        s1.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )

    def encode(q):
        return s1.base.transfer.encode(
            tok, {"system": s.SYSTEM, "user": q.prompt, "gold": q.answer}
        )[0]

    if [encode(q) for q in prior.data.questions(prior.NEW)] != prior.inputs(prior.NEW):
        raise ValueError("Tokenizer changed")
    # The gold response is excluded from the input, including the last token.
    ids = [encode(q) for q in questions()]
    if ids != [encode(q._replace(answer="unused")) for q in questions()]:
        raise ValueError("Answer leaked")
    ROOT.mkdir(parents=True, exist_ok=True)
    t.j.c.save(READY, config(), ids, checked)
    print(
        "Verified single-token record, quantity and distractor changes", N, flush=True
    )


def job():
    from campaign import Work

    return Work(
        "reason-boundary-inputs",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--boundary-inputs"),
        (prior.data.READY, prior.fit.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
