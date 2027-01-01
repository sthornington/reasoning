"""Sealed within-problem comparisons of wording and structural transfer."""

import random
import sys
from functools import cache
from itertools import pairwise, product
from pathlib import Path

import dense_three_inventory as x
from binding_portable import checksum
from width_study import read

t, s, c, b, j = x.t, x.s, x.c, x.b, x.j
SCRIPT = Path(__file__)
ROOT = c.ROOT / "transfer"
SEAL = ROOT / "seed.json"
FAMILIES = tuple(t.KINDS)
VIEWS = ("familiar", "words", "structure")
N = 32 * len(VIEWS) * 12


def graph(kind, names, side, changed):
    a, bname, u, v, p, q, r, z = names
    if kind == "order":
        if changed:
            outer = [(u, a), (a, v), (p, bname), (bname, q)]
            return [*outer, (v, p) if side else (q, u)]
        return list(pairwise([a, u, v, bname] if side else [bname, u, v, a]))
    if kind != "route":
        raise ValueError("Not a graph family")
    if changed:
        outer = [(a, u), (v, bname), (p, r), (z, q)]
        return [*outer, *([(u, v), (r, z)] if side else [(u, z), (r, v)])]
    return [(a, u), (u, v) if side else (v, u), (v, bname)]


def question(kind, view, names, values, side, direction, order):
    a, bname = names[:2]
    limit, lo, hi, extra = values
    changed = view == "structure"
    words = view == "words"
    op = "at least" if direction else "less than"
    if kind == "parcel":
        n = hi if side else lo
        target = f"Parcel {a} weighs {n} kg."
        distractor = f"Parcel {bname} weighs {extra} kg."
        text = f"{target} {distractor}" if not changed else f"{distractor} {target}"
        text += f" Does parcel {a} weigh {op} {limit} kg?"
        if words:
            text = f"The mass of package {a} is {n} kg. Package {bname} has a mass of {extra} kg. Is the mass of {a} {op} {limit} kg?"
        yes = n >= limit
    elif kind == "inventory":
        start = extra + (limit if changed else (hi if side else lo))
        threshold = (lo if side else hi) if changed else limit
        irrelevant = limit + extra + (11 if changed else 0)
        text = (
            f"Shelf {bname} holds {irrelevant} parts. Shelf {a} held {start} parts. "
            f"A worker removed {extra} parts from shelf {a}. Is the number of parts left on shelf {a} {op} {threshold}?"
        )
        if words:
            text = (
                f"Bin {bname} has {irrelevant} items. Bin {a} had {start} items before {extra} were taken out. "
                f"Does bin {a} now have {op} {threshold} items?"
            )
        yes = start - extra >= threshold
    else:
        graph_edges = graph(kind, names, side, changed)
        edges = [graph_edges[k] for k in order]
        if sorted(order) != list(range(len(graph_edges))):
            raise ValueError("Order changed the story")
        yes = t.reach(edges, a, bname)
        if kind == "order":
            if yes == t.reach(edges, bname, a):
                raise ValueError("Ambiguous order")
            op = "earlier" if direction else "later"
            lines = " ".join(f"{u} arrived earlier than {v}." for u, v in edges)
            text = f"There were no ties. {lines} Did {a} arrive {op} than {bname}?"
            if words:
                lines = " ".join(
                    f"{u} reached the finish before {v}." for u, v in edges
                )
                text = f"All finish times were distinct. {lines} Was {a} {op} than {bname} at the finish?"
        else:
            op = "possible" if direction else "impossible"
            lines = ", ".join(f"{u} to {v}" for u, v in edges)
            text = f"These are the only one-way flights: {lines}. Is it {op} to travel from {a} to {bname} using these flights, allowing connections?"
            if words:
                lines = ", ".join(f"{u} to {v}" for u, v in edges)
                text = f"The entire list of directed train services is {lines}. With changes of train allowed, is a trip from {a} to {bname} {op}?"
    if yes != bool(side):
        raise ValueError("Premise mismatch")
    return text, yes == bool(direction)


def generate(seed):
    rng = random.Random(seed)
    tags = rng.sample(
        [letter + str(i) for letter in "LPNQSX" for i in range(10, 99)], 8 * 32
    )
    rows = []
    for kind, i in product(FAMILIES, range(8)):
        names = tuple(tags.pop() for _ in range(8))
        limit = rng.randrange(48, 92)
        vals = (
            limit,
            limit - rng.randrange(1, 8),
            limit + rng.randrange(1, 8),
            rng.randrange(12, 35),
        )
        order = rng.sample(range(3), 3)
        m = 5 if kind == "order" else 6
        extended = rng.sample(range(m), m)
        for view, side, direction in product(VIEWS, (0, 1), (0, 1)):
            group = f"repeat-{view}-{kind}-{i}"
            perm = extended if view == "structure" else order
            prompt, right = question(kind, view, names, vals, side, direction, perm)
            if view == "familiar" and (prompt, right) != t.problem(
                kind, names[:4], order, *vals, side, direction
            ):
                raise ValueError("Original wording not preserved")
            for code, (yes, no) in s.CODES.items():
                uid = f"{group}-{side}-{direction}-{code}"
                text = (
                    prompt
                    + f" Reply with {yes} for yes or {no} for no. Give only that answer."
                )
                rows.append(
                    s.Case(
                        uid,
                        group,
                        kind,
                        side,
                        direction,
                        code,
                        text,
                        yes if right else no,
                    )
                )
    if (
        len(rows) != N
        or len({q.prompt for q in rows}) != N
        or len({q.uid for q in rows}) != N
    ):
        raise ValueError("Duplicate question")
    rng.shuffle(rows)
    return {s.TEST: rows}


def spec():
    return {
        **x.spec(),
        "transfer_driver": checksum(SCRIPT),
        "prior": read(x.SEAL)["digest"],
    }


@cache
def stage():
    z = j.d.previous.isolate(x)
    z.N, z.KINDS, z.ROOT, z.SEAL, z.SCRIPT = N, FAMILIES, ROOT, SEAL, SCRIPT
    z.generate, z.spec = generate, spec
    check = z.questions

    @cache
    def questions():
        rows = check()
        used = {q.prompt for q in x.questions()}
        if any(q.prompt in used for q in rows):
            raise ValueError("Earlier inventory problem")
        return rows

    z.questions = questions
    return z


def jobs():
    from campaign import Work

    for task in stage().jobs():
        deps = task.requires
        if task.key == "shelf-seal":
            deps = (*deps, x.SEAL)
        yield Work(
            task.key.replace("shelf-", "three-generalize-"),
            task.marker,
            task.command,
            deps,
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        z = stage()
        name = sys.argv[1]
        if name == "seal":
            z.seal()
        elif name == t.REF:
            z.questions()
            z.study().student().run(t.REF, t.DIRECT)
        elif name == t.TEACHER:
            z.questions()
            z.study().teacher().run()
        else:
            z.run(name)
