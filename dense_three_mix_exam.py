"""New matched worlds with recombined language and unfamiliar descriptions."""

import sys
from functools import cache
from itertools import pairwise
from pathlib import Path

import dense_three_mix_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
mix = fit.inputs
selected = mix.selected
prior, s = mix.prior, mix.prior.s
ROOT = mix.ROOT / "test"
READY, DEST = ROOT / "sealed.json", ROOT / "teacher.json"
COMPOSED, NEW = PANELS = "composed", "novel"
SEED = 9681423
N = 2 * prior.N
section = lambda p: slice(prior.N * PANELS.index(p), prior.N * (PANELS.index(p) + 1))


def fresh(kind, names, values, states, order, query, direction):
    a, d = names[query * 3], names[query * 3 + 2]
    if kind in ("parcel", "inventory"):
        limit, taken, lo, hi = values
        v = [(lo, hi)[state][i] for i, state in enumerate(states)]
        if kind == "parcel":
            facts = f"The scale reads {v[0]} kg for box {names[0]} and {v[1]} kg for box {names[3]}."
            op = "no lighter than" if direction else "lighter than"
            ask = f"Is box {a} {op} {limit} kg?"
            truth = v[query] >= limit
        else:
            initial = [n + taken for n in v]
            facts = (
                f"Drawer {names[0]} started with {initial[0]} coins and drawer {names[3]} with {initial[1]}. "
                f"Someone spent {taken} coins from each drawer."
            )
            op = "enough" if direction else "too few"
            ask = f"Does drawer {a} now hold {op} coins to pay a bill of {limit} coins?"
            truth = initial[query] - taken >= limit
    elif kind in ("order", "route"):
        edges = []
        for i, state in enumerate(states):
            x, y, z = names[3 * i : 3 * i + 3]
            if kind == "order":
                edges.extend(pairwise((x, y, z) if state else (z, y, x)))
            else:
                edges.extend([(x, y), (y, z) if state else (z, y)])
        edges = [edges[j] for j in order]
        truth = any(x == a and y == z and w == d for x, y in edges for z, w in edges)
        if kind == "order":
            facts = "The queue has no ties. " + " ".join(
                f"{x} is ahead of {y}." for x, y in edges
            )
            op = "closer to the front" if direction else "farther from the front"
            ask = f"Is {a} {op} than {d}?"
        else:
            facts = "Trains run only as listed, in one direction. " + " ".join(
                f"A train goes from {x} to {y}." for x, y in edges
            )
            op = "can" if direction else "cannot"
            ask = f"Is it true that a passenger starting at {a} {op} get to {d}, with transfers allowed?"
    else:
        raise ValueError("Unknown problem")
    if truth != bool(states[query]):
        raise ValueError("New language changed the decision")
    return facts, ask, truth == bool(direction)


def describe(p, kind, names, *args):
    ids = [n.translate(str.maketrans("AMUWYZ", "NQSTVX")) for n in names]
    if p == NEW:
        return fresh(kind, ids, *args)
    # Determine the combination at the scenario level, before varying facts.
    if p != COMPOSED:
        raise ValueError("Unknown format")
    choice = mix.PANELS[forms()[kind, ids[0]]]
    return mix.mix(choice, kind, ids, *args)


@cache
def forms():
    import random

    rng = random.Random(SEED)
    ids = rng.sample([f"{a}{n}" for a in "NQSTVX" for n in range(100, 999)], 192)
    return {
        (kind, ids[-1 - 6 * (8 * j + i)]): i % 2
        for j, kind in enumerate(prior.panel.FAMILIES)
        for i in range(8)
    }


@cache
def questions():
    out = []
    for p in PANELS:
        z = isolated(prior)
        z.SEED = SEED
        z.scenario = lambda *a, p=p: describe(p, *a)
        out.extend(q._replace(uid=p + "-" + q.uid) for q in z.questions())
    if (
        len({q.prompt for q in out}) != N
        or len({q.uid for q in out}) != N
        or prior.pairs(out[: prior.N]) != prior.pairs(out[prior.N :])
        or any(
            a.answer != b.answer
            for a, b in zip(out[: prior.N], out[prior.N :], strict=True)
        )
    ):
        raise ValueError("Changed test cell")
    return out


def config():
    return {
        "source": [
            checksum(m.SCRIPT) for m in (sys.modules[__name__], mix, prior, fit)
        ],
        "seed": SEED,
        "questions": digest([q.prompt for q in questions()]),
        "frozen": [read(fit.marker(c))["digest"] for c in fit.CUTS],
        "training": read(mix.READY)["digest"],
        "tokenizer": prior.previous.stock.base.config()["tokenizer"],
    }


def pipeline():
    z = isolated(mix.known)
    z.SCRIPT, z.ROOT, z.READY, z.N = SCRIPT, ROOT, READY, N
    z.config, z.questions = config, questions
    check = z.checked
    z.checked = lambda file=READY: check(file)
    return z


@cache
def checked(file=READY):
    seq = pipeline().checked(file)
    seen = set(map(tuple, seq))
    for m in (mix, mix.earlier, mix.known, mix.earlier.graphs, mix.recorder.data):
        other = prior.cut.parent.STORE.load(m.READY, m.config())["inputs"]
        if seen.intersection(map(tuple, other)):
            raise ValueError("Repeated history in fresh test")
    return seq


@cache
def reference():
    z = isolated(prior.previous.direct)
    z.SCRIPT, z.DEST, z.cases = SCRIPT, DEST, sys.modules[__name__]
    return z.reference()


def jobs():
    from campaign import Work

    yield Work(
        "mix-fresh-inputs",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--mix-test", "seal"),
        (mix.READY, *(fit.marker(c) for c in fit.CUTS)),
    )
    yield Work(
        "mix-fresh-teacher",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "teacher"),
        (READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (arg,) = sys.argv[1:]
        if arg == "seal":
            for c in fit.CUTS:
                fit.checked(c)
            pipeline().prepare()
            print("Verified fresh test histories", len(checked()))
        elif arg == "teacher":
            reference().run()
        else:
            raise ValueError("Unknown stage")
