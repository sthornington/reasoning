"""Test whether an apparent route solver checks the destination or joins edges."""

import random
import sys
from collections import Counter
from functools import cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import dense_three_tangent_trial as selected
import dense_three_wording_fresh as earlier
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = selected.study.ROOT / "detour"
READY, DEST = ROOT / "sealed.json", ROOT / "teacher.json"
SEED = 62481073
FLIGHT, ROAD = PANELS = "flight", "road"
SHORT, END, START, MIDDLE = KINDS = "simple", "arrival", "departure", "interior"
prior, s = earlier.prior, earlier.s
N = 2 * prior.N
panel = SimpleNamespace(FAMILIES=KINDS)
cross = isolated(prior)
cross.panel = panel
pairs = cross.pairs


def graph(kind, names, opened):
    """Two paths of three flights each. Only the first one is queried."""
    a, b, c, d, w, x, y, z = names
    if kind == SHORT:
        return [(a, b), (b, d) if opened else (d, b)]
    if kind not in KINDS:
        raise ValueError("Unknown graph")
    edges = [(a, b), (b, c), (c, d), (w, x), (x, y), (y, z)]
    if not opened:
        if kind == END:
            edges[2] = (d, c)
        elif kind == START:
            edges[0] = (b, a)
        else:
            edges[1], edges[4] = (b, y), (x, c)
    return edges


def degrees(edges):
    return Counter(a for a, _ in edges), Counter(b for _, b in edges)


def validate(kind, names):
    if len(names) != 8 or len(set(names)) != 8:
        raise ValueError("Repeated vertex")
    a, d = names[0], names[3]
    off, on = (graph(kind, names, state) for state in (0, 1))
    if kind == MIDDLE and (
        degrees(off) != degrees(on)
        or [e for e in on if a in e or d in e] != [e for e in off if a in e or d in e]
    ):
        raise ValueError("Endpoint or degree leak")
    for enabled, edges in enumerate((off, on)):
        outgoing, incoming = degrees(edges)
        if (incoming[d] > 0) != (enabled or kind not in (SHORT, END)) or (
            outgoing[a] > 0
        ) != (enabled or kind != START):
            raise ValueError("Unexpected endpoint diagnostic")
        if prior.panel.t.reach(edges, a, d) != bool(enabled):
            raise ValueError("Wrong route")


def describe(p, edges, a, d, direction):
    if p == FLIGHT:
        facts = (
            "These are the only one-way flights: "
            + ", ".join(f"{x} to {y}" for x, y in edges)
            + "."
        )
        op = "possible" if direction else "impossible"
        ask = f"Is it {op} to travel from {a} to {d} using these flights, allowing connections?"
    elif p == ROAD:
        facts = (
            "The only directed roads run "
            + ", ".join(f"from {x} to {y}" for x, y in edges)
            + "."
        )
        op = "reachable" if direction else "unreachable"
        ask = f"Is {d} {op} from {a} by following one or more of these roads?"
    else:
        raise ValueError("Unknown description")
    return facts + " " + ask


def worlds():
    rng = random.Random(SEED)
    names = rng.sample(
        [f"{c}{i}" for c in "EFHJKL" for i in range(100, 999)], len(KINDS) * 8 * 16
    )
    for n in range(8):
        # Same edge positions for the three longer conditions, randomized separately per world.
        short = rng.sample(range(4), 4)
        long = rng.sample(range(12), 12)
        for kind in KINDS:
            records = tuple(tuple(names.pop() for _ in range(8)) for _ in range(2))
            for rec in records:
                validate(kind, rec)
            yield kind, n, records, short if kind == SHORT else long


def solve(edges, start, end):
    """Enumerate paths of length two or three independently of transitive closure."""
    inflow = {a for a, b in edges if b == end}
    outflow = {b for a, b in edges if a == start}
    return bool(inflow & outflow) or any(a in outflow and b in inflow for a, b in edges)


@cache
def questions():
    panels = {p: [] for p in PANELS}
    for kind, n, records, order in worlds():
        for left, right in product(range(2), repeat=2):
            states = left, right
            pool = graph(kind, records[0], left) + graph(kind, records[1], right)
            edges = [pool[j] for j in order]
            for query, direction in product(range(2), repeat=2):
                a, d = records[query][0], records[query][3]
                truth = solve(edges, a, d)
                if truth != prior.panel.t.reach(edges, a, d) or truth != bool(
                    states[query]
                ):
                    raise ValueError("Connectivity solvers disagree")
                group = f"cross-{query}{states[1 - query]}-{kind}-{n}"
                for p in PANELS:
                    prefix = describe(p, edges, a, d, direction)
                    for code, (yes, no) in s.CODES.items():
                        text = f"{prefix} Reply with {yes} for yes or {no} for no. Give only that answer."
                        uid = f"{p}-{group}-{int(truth)}-{direction}-{code}"
                        panels[p].append(
                            s.Case(
                                uid,
                                group,
                                kind,
                                int(truth),
                                direction,
                                code,
                                text,
                                yes if truth == bool(direction) else no,
                            )
                        )
    for part in panels.values():
        random.Random(SEED + 1).shuffle(part)
    qs = panels[FLIGHT] + panels[ROAD]
    if (
        len(qs) != N
        or len({q.uid for q in qs}) != N
        or len({q.prompt for q in qs}) != N
        or pairs(panels[FLIGHT]) != pairs(panels[ROAD])
        or any(a.answer != b.answer for a, b in zip(*panels.values(), strict=True))
    ):
        raise ValueError("Not a complete matched design")
    return qs


def section(p):
    i = PANELS.index(p) * prior.N
    return slice(i, i + prior.N)


def config():
    return {
        "driver": checksum(SCRIPT),
        "generation": [
            checksum(x.SCRIPT) for x in (earlier, prior, selected, selected.source)
        ],
        "seed": SEED,
        "prompts": digest([q.prompt for q in questions()]),
        "known": read(earlier.READY)["digest"],
        "frozen": [read(selected.study.marker(c))["digest"] for c in selected.fit.CUTS],
        "tokenizer": prior.previous.stock.base.config()["tokenizer"],
    }


def pipeline():
    z = isolated(earlier)
    z.SCRIPT, z.ROOT, z.READY, z.N = SCRIPT, ROOT, READY, N
    z.config, z.questions = config, questions
    check = z.checked
    z.checked = lambda file=READY: check(file)
    return z


@cache
def checked(file=READY):
    ids = pipeline().checked(file)
    if set(map(tuple, ids)) & set(map(tuple, earlier.checked())):
        raise ValueError("Reused wording panel")
    return ids


def prepare():
    for cut in selected.fit.CUTS:
        selected.checked(cut)
    pipeline().prepare()
    seq = checked()
    print("Checked new routes", len(seq), min(map(len, seq)), max(map(len, seq)))


@cache
def reference():
    z = isolated(prior.previous.direct)
    z.SCRIPT, z.DEST, z.cases = SCRIPT, DEST, sys.modules[__name__]
    return z.reference()


def jobs():
    from campaign import Work

    yield Work(
        "detour-seal",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--detour", "seal"),
        (earlier.READY, *(selected.study.marker(c) for c in selected.fit.CUTS)),
    )
    yield Work(
        "detour-direct",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "teacher"),
        (READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (mode,) = sys.argv[1:]
        if mode == "seal":
            prepare()
        elif mode == "teacher":
            reference().run()
        else:
            raise ValueError("Unknown route stage")
