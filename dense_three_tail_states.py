"""Record both possible one-token continuations for a balanced calibration sample."""

import random
from functools import cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import dense_three_roles_data as data
from binding_portable import checksum
from dense_action_parent import isolated
from dense_three_boundary import LABELS
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = data.ROOT.parent / "continuation"
READY = ROOT / "after.json"
SEED = 7119361
capture = data.capture


def select(qs):
    index = {q.uid: i for i, q in enumerate(qs)}
    if len(index) != len(qs) or len(qs) != data.cases.N:
        raise ValueError("Incomplete calibration")
    rng = random.Random(SEED)
    bits = list(product((0, 1), repeat=2))
    keep = []
    for kind, world, limit, code in product(
        data.cases.FAMILIES, range(8), range(3), data.cases.s.CODES
    ):
        # Pair the four name/rule combinations with a random order of the amounts.
        for (query, direction), (a, b) in zip(bits, rng.sample(bits, 4), strict=True):
            i = index[kind, world, query, a, b, limit, direction, code]
            keep.append(i)
    if len(set(keep)) * 2 != capture.N:
        raise ValueError("Unbalanced name and rule combinations")
    return keep


def suffixes(qs, tokens):
    seq = [
        [*tokens[i], LABELS[label]]
        for i in select(qs)
        for label in data.cases.s.CODES[qs[i].code]
    ]
    if len(set(map(tuple, seq))) != capture.N or max(map(len, seq)) >= 488:
        raise ValueError("Invalid continuation sample")
    return seq


@cache
def inputs():
    return suffixes(data.questions(), data.inputs().checked())


@cache
def recorder():
    z = isolated(capture)
    z.READY = READY
    z.data = SimpleNamespace(
        TRAIN="continuation", checked=lambda: {"continuation": inputs()}
    )
    z.config = lambda: {
        **capture.config(),
        "split": "continuation",
        "collector": checksum(SCRIPT),
        "inputs": read(data.READY)["digest"],
        "seed": SEED,
        "selection": digest(inputs()),
    }
    check = z.checked
    z.checked = lambda file=READY: check(file)
    return z


def job():
    from campaign import Work

    return Work(
        "selector-tail-states",
        READY,
        (*capture.t.j.c.d.job().command[:-2], SCRIPT.name),
        (data.READY, capture.BUILD, capture.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        ROOT.mkdir(exist_ok=True, parents=True)
        recorder().run()
