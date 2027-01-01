"""Change every last-digit cue without changing any correct arithmetic decision."""

import random
import sys
from functools import cache
from itertools import product
from pathlib import Path
from typing import NamedTuple

import dense_three_mix_exam as earlier
import dense_three_select_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = fit.ROOT / "digits"
READY, DEST = ROOT / "sealed.json", ROOT / "teacher.json"
SEED = 14871953
INSIDE, ACROSS = PANELS = "inside", "across"
PARCEL, INVENTORY = TASKS = "parcel", "inventory"
prior, s = earlier.prior, earlier.s
selected = earlier.selected
N = 2 * prior.N


class Key(NamedTuple):
    task: str
    scenario: int
    first: int
    second: int
    threshold: int
    query: int
    rule: int
    code: str


class World(NamedTuple):
    names: tuple
    tens: int
    quota: int
    lower: int


@cache
def worlds():
    rng = random.Random(SEED)
    names = rng.sample(
        [f"{prefix}{n}" for prefix in "IQSOTX" for n in range(100, 999)], 32
    )
    out = {}
    for task in TASKS:
        lower = [0, 1] * 4
        rng.shuffle(lower)
        for i in range(8):
            out[task, i] = World(
                (names.pop(), names.pop()),
                rng.choice((50, 60, 70, 80)),
                rng.choice((20, 30)),
                lower[i],
            )
    return out


@cache
def keys():
    seq = [
        Key(*x)
        for x in product(TASKS, range(8), *(range(2) for _ in range(5)), s.CODES)
    ]
    random.Random(SEED + 1).shuffle(seq)
    return tuple(seq)


def values(k, panel):
    if panel not in PANELS:
        raise ValueError("Unknown shift")
    w = worlds()[k.task, k.scenario]
    origin = w.tens + (5 if panel == ACROSS else 0)
    amounts = tuple(
        origin + ((1, 4) if j == w.lower else (6, 9))[b]
        for j, b in enumerate((k.first, k.second))
    )
    return amounts, origin + (3, 7)[k.threshold]


def predicate(k):
    """Derive the answer from the design independently of the written numbers."""
    lower = worlds()[k.task, k.scenario].lower
    high = (k.first, k.second)[k.query]
    if k.query == lower:
        return bool(high and not k.threshold)
    return bool(high or not k.threshold)


def question(k, panel):
    w = worlds()[k.task, k.scenario]
    a, b = w.names
    query = w.names[k.query]
    (x, y), threshold = values(k, panel)
    op = "at least" if k.rule else "less than"
    if k.task == PARCEL:
        facts = f"Parcel {a} weighs {x} kg. Parcel {b} weighs {y} kg."
        ask = f"Does parcel {query} weigh {op} {threshold} kg?"
        value, bound = (x, y)[k.query], threshold
    else:
        removed = threshold - w.quota
        facts = (
            f"Shelf {a} held {x} parts. Shelf {b} held {y} parts. "
            f"A worker removed {removed} parts from each shelf."
        )
        ask = f"Are there {op} {w.quota} parts left on shelf {query}?"
        value, bound = (x, y)[k.query] - removed, w.quota
    if value == bound or (value > bound) != predicate(k) or not 0 < value < 100:
        raise ValueError("Arithmetic mismatch")
    yes, no = s.CODES[k.code]
    text = (
        f"{facts} {ask} Reply with {yes} for yes or {no} for no. Give only that answer."
    )
    group = f"digits-{k.task}-{k.scenario}-{k.query}"
    uid = f"{panel}-{group}-{k.first}{k.second}{k.threshold}{k.rule}-{k.code}"
    answer = yes if (value >= bound) == bool(k.rule) else no
    return s.Case(uid, group, k.task, int(predicate(k)), k.rule, k.code, text, answer)


def section(p):
    i = PANELS.index(p) * prior.N
    return slice(i, i + prior.N)


@cache
def questions():
    qs = [question(k, p) for p in PANELS for k in keys()]
    if (
        len(keys()) != prior.N
        or len(set(keys())) != prior.N
        or len({q.prompt for q in qs}) != N
        or len({q.uid for q in qs}) != N
    ):
        raise ValueError("Missing or repeated history")
    for k, x, y in zip(keys(), qs[section(INSIDE)], qs[section(ACROSS)], strict=True):
        (a, b), t = values(k, INSIDE)
        (c, d), u = values(k, ACROSS)
        if (
            x.answer != y.answer
            or x.side != y.side
            or (c - a, d - b, u - t) != (5, 5, 5)
            or any((v % 10 > 5) == ((v + 5) % 10 > 5) for v in (a, b, t))
            or t // 10 != a // 10
            or a // 10 != b // 10
            or c // 10 == d // 10
        ):
            raise ValueError("Last digit or order did not change as designed")
    return qs


def config():
    return {
        "driver": checksum(SCRIPT),
        "generator": checksum(earlier.mix.known.SCRIPT),
        "frozen": [read(fit.marker(c))["digest"] for c in fit.CUTS],
        "earlier": read(earlier.READY)["digest"],
        "prompts": digest([q.prompt for q in questions()]),
        "tokenizer": prior.previous.stock.base.config()["tokenizer"],
        "seed": SEED,
    }


def pipeline():
    z = isolated(earlier.mix.known)
    z.SCRIPT, z.ROOT, z.READY, z.N = SCRIPT, ROOT, READY, N
    z.config, z.questions = config, questions
    original = z.checked
    z.checked = lambda file=READY: original(file)
    return z


@cache
def checked(file=READY):
    ids = pipeline().checked(file)
    seen = set(map(tuple, ids))
    m = earlier.mix
    for phase in (earlier, m, m.earlier, m.known, m.earlier.graphs, m.recorder.data):
        original = prior.cut.parent.STORE.load(phase.READY, phase.config())["inputs"]
        if seen.intersection(map(tuple, original)):
            raise ValueError("Overlapping token sequences")
    return ids


@cache
def reference():
    z = isolated(prior.previous.direct)
    z.SCRIPT, z.DEST, z.cases = SCRIPT, DEST, sys.modules[__name__]
    return z.reference()


def jobs():
    from campaign import Work

    yield Work(
        "digits-seal",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--digit-shift",
            "seal",
        ),
        (earlier.READY, *(fit.marker(c) for c in fit.CUTS)),
    )
    yield Work(
        "digits-teacher",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "teacher"),
        (READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (mode,) = sys.argv[1:]
        if mode == "seal":
            for c in fit.CUTS:
                fit.checked(c)
            pipeline().prepare()
            print("Verified independent last-digit contrasts", len(checked()))
        elif mode == "teacher":
            reference().run()
        else:
            raise ValueError("Invalid mode")
