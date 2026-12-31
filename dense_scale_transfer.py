"""Frozen comparison of a recipient edit on fresh numbers, orders and routes."""

import random
import sys
from functools import cache
from itertools import pairwise, product
from pathlib import Path

import dense_scale_recipient as d
from binding_portable import checksum
from width_study import read

c, s, j = d.c, d.l.s, d.j
r = d.t.r
SCRIPT = Path(__file__)
ROOT = d.ROOT / "transfer"
SEAL = ROOT / "seal.json"
KINDS = ("parcel", "inventory", "order", "route")
N = 384
REF = "padded"
DIRECT, LONG = r.origin.MODES
ARMS = (REF, c.BASE, "silent", "own", "inverse", c.RESET)
TEACHER = "120B"


def reach(edges, start, end):
    found = {start}
    while True:
        more = {b for a, b in edges if a in found} - found
        if not more:
            return end in found
        found.update(more)


def problem(kind, names, order, limit, low, high, extra, side, direction):
    a, b, u, v = names
    n = high if side else low
    op = "at least" if direction else "less than"
    if kind == "parcel":
        text = f"Parcel {a} weighs {n} kg. Parcel {b} weighs {extra} kg. Does parcel {a} weigh {op} {limit} kg?"
        return text, (n >= limit) == bool(direction)
    if kind == "inventory":
        text = f"Shelf {b} holds {extra + limit} parts. Shelf {a} held {n + extra} parts. A worker removed {extra} parts from shelf {a}. Is the number of parts left on shelf {a} {op} {limit}?"
        return text, ((n + extra) - extra >= limit) == bool(direction)
    if kind == "order":
        chain = [a, u, v, b] if side else [b, u, v, a]
        edges = list(pairwise(chain))
        lines = [f"{i} arrived earlier than {k}." for i, k in edges]
        rule = "earlier" if direction else "later"
        text = (
            "There were no ties. "
            + " ".join(lines[i] for i in order)
            + f" Did {a} arrive {rule} than {b}?"
        )
        start, end = (a, b) if direction else (b, a)
        return text, reach(edges, start, end)
    if kind != "route":
        raise ValueError("Unknown family")
    # Only the middle connection changes direction.
    edges = [(a, u), (u, v) if side else (v, u), (v, b)]
    lines = [f"{i} to {k}" for i, k in edges]
    rule = "possible" if direction else "impossible"
    text = (
        "These are the only one-way flights: "
        + ", ".join(lines[i] for i in order)
        + f". Is it {rule} to travel from {a} to {b} using these flights, allowing connections?"
    )
    return text, reach(edges, a, b) == bool(direction)


def generate(seed):
    rng = random.Random(seed)
    names = rng.sample(
        [letter + str(k) for letter in "LPNQSX" for k in range(10, 99)], 128
    )
    rows = []
    for kind in KINDS:
        for k in range(8):
            group = f"transfer-{kind}-{k}"
            ids = tuple(names.pop() for _ in range(4))
            order = rng.sample(range(3), 3)
            limit = rng.randrange(48, 92)
            low = limit - rng.randrange(1, 8)
            high = limit + rng.randrange(1, 8)
            extra = rng.randrange(12, 35)
            for side, direction, code in product(range(2), range(2), s.CODES):
                text, right = problem(
                    kind, ids, order, limit, low, high, extra, side, direction
                )
                if right != (side == direction):
                    raise ValueError("Wrong problem construction")
                yes, no = s.CODES[code]
                prompt = (
                    text
                    + f" Reply with {yes} for yes or {no} for no. Give only that answer."
                )
                rows.append(
                    s.Case(
                        f"{group}-{side}-{direction}-{code}",
                        group,
                        kind,
                        side,
                        direction,
                        code,
                        prompt,
                        yes if right else no,
                    )
                )
    if (
        len(rows) != N
        or len({q.prompt for q in rows}) != N
        or len({q.uid for q in rows}) != N
    ):
        raise ValueError("Duplicate questions")
    rng.shuffle(rows)
    return {s.TEST: rows}


def spec():
    return {
        "driver": checksum(SCRIPT),
        "recipient": read(d.READY)["digest"],
        "teacher": s.clock.g.live.model_id("teacher"),
        "base": read(d.t.d.READY)["digest"],
        "original": checksum(s.SCRIPT),
        "execution": checksum(r.origin.SCRIPT),
    }


@cache
def panel():
    z = j.d.previous.isolate(s)
    z.KINDS = KINDS
    z.ROOT, z.SEAL = ROOT, SEAL
    z.SIZES = {s.TEST: N}
    z.generate, z.spec = generate, spec
    study = z.study
    z.study = lambda file=SEAL: study(file)
    return z


def seal():
    d.checked(verify=True)
    panel().freeze()
    old = {q.prompt for qs in s.study().values() for q in qs}
    old.update(q.prompt for q in d.t.rep.x.panel().study()[s.TEST])
    if any(q.prompt in old for q in panel().study()[s.TEST]):
        raise ValueError("A prior question was reused")


def deployment(m):
    if m in (c.BASE, c.RESET):
        return d.t.d.deployment(d.x.FIT)
    if m == REF:
        return d.t.d.original(REF)
    return d.deployment(m)


@cache
def student():
    isolate = j.d.previous.isolate
    z = isolate(r.origin)
    z.s = panel()
    z.t = isolate(r.t)
    z.t.deployment = deployment
    z.t.WIDE = REF
    z.ROOT = ROOT / "student"
    z.ORDER, z.EXTENDED = ARMS, ARMS
    return z


@cache
def teacher():
    z = j.d.previous.isolate(d.p.f.teacher)
    z.s = panel()
    z.ROOT = ROOT / "teacher"
    return z


def jobs(mode):
    from campaign import Work

    z = student()
    name = "recipient-transfer-"
    if mode == "seal":
        yield Work(
            name + mode, SEAL, ("python3", "-B", SCRIPT.name, "seal"), (d.READY,)
        )
        return
    if mode == TEACHER:
        yield Work(
            name + mode,
            teacher().marker(s.TEST),
            ("./vllm-run", "memory_watch.py", SCRIPT.name, mode),
            (SEAL, z.marker(c.RESET)),
        )
        return
    if mode not in (DIRECT, LONG):
        raise ValueError("Unknown budget")
    for m in ARMS:
        deps = [SEAL, d.READY]
        if m != REF or mode == LONG:
            deps.append(z.marker(REF))
        if mode == LONG:
            deps.extend([teacher().marker(s.TEST), z.marker(c.RESET)])
        if m == c.RESET:
            deps.extend(z.marker(a, mode) for a in ARMS[:-1])
        yield Work(
            name + mode + "-" + m,
            z.marker(m, mode),
            (*j.c.d.job().command[:-2], SCRIPT.name, mode, m),
            tuple(dict.fromkeys(deps)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        mode = sys.argv[1]
        if mode == "seal":
            seal()
        elif mode == TEACHER:
            teacher().run()
        else:
            student().run(sys.argv[2], mode)
