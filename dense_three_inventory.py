"""Vary the relevance of an arithmetic shortcut with otherwise matched prompts."""

import random
import sys
from functools import cache
from itertools import product
from pathlib import Path

import dense_three_coverage as c
from binding_portable import checksum
from skills_probe import digest
from width_study import read

b, j = c.b, c.j
t, s = b.t, b.t.s
SCRIPT = Path(__file__)
ROOT = c.ROOT / "inventory"
SEAL = ROOT / "seed.json"
KINDS = ("linked", "start_low", "start_high", "remove_low", "remove_high")
ORDER = (b.PAD, c.BEFORE, c.RANDOM, c.ZERO, c.FLIP, c.BOTH, b.RESET)
N = 8 * len(KINDS) * 12


def variants(limit, amount, below, above, gap):
    """All five groups have the same two final totals and the same threshold."""
    center = limit + amount
    if not 0 < max(below, above) < gap < min(limit, amount):
        raise ValueError("Invalid distances")
    for kind, side in product(KINDS, (0, 1)):
        change = above if side else -below
        distractor = center
        if kind.endswith("low"):
            distractor -= gap
        if kind.endswith("high"):
            distractor += gap
        start, removed = center + change, amount
        if kind.startswith("remove"):
            start, removed = center, amount - change
        if (start - removed >= limit) != bool(side) or (
            kind != "linked" and (start > distractor) != kind.endswith("low")
        ):
            raise ValueError("Invalid counterfactual")
        yield kind, side, distractor, start, removed


def generate(seed):
    rng = random.Random(seed)
    names = rng.sample(
        [letter + str(k) for letter in "LPNQSX" for k in range(10, 99)], 16
    )
    rows = []
    for i in range(8):
        a, bname = names.pop(), names.pop()
        limit = rng.randrange(48, 92)
        amount = rng.randrange(12, 35)
        below, above = rng.randrange(1, 8), rng.randrange(1, 8)
        gap = rng.randrange(8, 12)
        for kind, side, other, start, removed in variants(
            limit, amount, below, above, gap
        ):
            group = f"shelf-{kind}-{i}"
            for direction, code in product((0, 1), s.CODES):
                op = "at least" if direction else "less than"
                yes, no = s.CODES[code]
                prompt = (
                    f"Shelf {bname} holds {other} parts. Shelf {a} held {start} parts. "
                    f"A worker removed {removed} parts from shelf {a}. "
                    f"Is the number of parts left on shelf {a} {op} {limit}?"
                    f" Reply with {yes} for yes or {no} for no. Give only that answer."
                )
                answer = yes if (start - removed >= limit) == bool(direction) else no
                rows.append(
                    s.Case(
                        f"{group}-{side}-{direction}-{code}",
                        group,
                        kind,
                        side,
                        direction,
                        code,
                        prompt,
                        answer,
                    )
                )
    if (
        len(rows) != N
        or len({q.prompt for q in rows}) != N
        or len({q.uid for q in rows}) != N
    ):
        raise ValueError("Repeated inventory prompt")
    rng.shuffle(rows)
    return {s.TEST: rows}


def files(key):
    if key not in ORDER:
        raise ValueError("Unknown inventory file")
    if key in (b.PAD, b.RESET):
        return b.adapter(b.PAD), b.PAD
    return c.deployment(key), c.VECTOR[key]


def spec():
    return {
        **t.spec(),
        "driver_inventory": checksum(SCRIPT),
        "generator": checksum(t.SCRIPT),
        "reader": read(c.READY)["digest"],
        "direction": read(b.READY)["digest"],
        "native": b.built(),
        "reference": t.deployment(t.REF)[1],
    }


@cache
def study():
    z = j.d.previous.isolate(t)
    z.ROOT, z.SEAL, z.SCRIPT = ROOT, SEAL, SCRIPT
    z.ARMS, z.KINDS, z.N = (t.REF,), KINDS, N
    z.spec, z.generate = spec, generate
    return z


@cache
def questions():
    qs = study().panel().study()[s.TEST]
    old = {q.prompt for q in b.confirm.questions()}
    old.update(q.prompt for k in c.tr.PANEL for q in c.tr.questions(k))
    for draw in c.r.DRAWS.values():
        old.update(q.prompt for q in draw.study().panel().study()[s.TEST])
    if any(q.prompt in old for q in qs):
        raise ValueError("Question reused")
    return qs


def seal():
    c.files(verify=True)
    b.checked_files()
    study().panel().freeze()
    questions()


def marker(key):
    if key not in ORDER:
        raise ValueError("Unknown inventory trial")
    return ROOT / (key + ".json")


@cache
def ids():
    questions()
    seq = study().student().checked(t.REF, t.DIRECT)["ids"][s.TEST]
    used = {tuple(x) for k in c.tr.PANEL for x in c.tr.inputs()[k]}
    if (
        len(seq) != N
        or len({tuple(x) for x in seq}) != N
        or any(tuple(x) in used or len(x) >= 488 for x in seq)
    ):
        raise ValueError("Prefix overlap or invalid length")
    return seq


def config(key):
    (_, ref, _), direction = files(key)
    return {
        "driver": checksum(SCRIPT),
        "panel": read(SEAL)["digest"],
        "prefixes": digest(ids()),
        "model": ref,
        "arm": key,
        "vector": b.checked_files()["vectors"][direction],
    }


def checked(key, file=None):
    path = marker(key)
    doc = j.c.load(file or path, config(key))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Changed trial")
    out = b.parse(raw.read_bytes(), N)
    if key == b.RESET and out[0] != checked(b.PAD)[0]:
        raise ValueError("Rollback failed")
    return out


def run(key):
    path = marker(key)
    if path.exists():
        return checked(key)
    cfg = config(key)
    (size, ref, paths), direction = files(key)
    seq = ids()
    verify = c.tr.r.t.a.verify
    verify(ref, paths)
    raw, seconds = b.d.source.f.v.c.base.native.execute(
        size,
        paths,
        seq + [seq[i] for i in b.d.source.repeats(N)],
        b.EXE,
        path,
        extra=(b.vector(direction),),
    )
    verify(ref, paths)
    doc = {"seconds": seconds, "sha": checksum(raw)}
    raw.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg, doc, lambda file: checked(key, file))
    print("Verified inventory comparison", key, N, round(seconds, 1), flush=True)


def jobs():
    from campaign import Work

    args = (*j.c.d.job().command[:-2], SCRIPT.name)
    yield Work(
        "shelf-seal",
        SEAL,
        ("python3", "-B", SCRIPT.name, "seal"),
        (c.READY, b.confirm.SEAL),
    )
    ref = study().student().marker(t.REF, t.DIRECT)
    yield Work("shelf-wide", ref, (*args, t.REF), (SEAL, c.marker(c.RESTORE)))
    deps = [SEAL, ref]
    for key in ORDER:
        path = marker(key)
        yield Work("shelf-" + key, path, (*args, key), tuple(deps))
        deps.append(path)
    yield Work(
        "shelf-teacher",
        study().teacher().marker(s.TEST),
        ("./vllm-run", "memory_watch.py", SCRIPT.name, t.TEACHER),
        tuple(deps),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        name = sys.argv[1]
        if name == "seal":
            seal()
        elif name == t.REF:
            questions()
            study().student().run(t.REF, t.DIRECT)
        elif name == t.TEACHER:
            questions()
            study().teacher().run()
        else:
            run(name)
