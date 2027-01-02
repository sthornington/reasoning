"""Change each arithmetic premise independently in exactly matched questions."""

import random
import sys
from dataclasses import replace
from functools import cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import dense_three_operand_pairs as earlier
import dense_three_response_support_panel as prior
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest

SCRIPT = Path(__file__)
a = prior.a
p, q, n = a.p, a.q, a.n
ROOT = prior.ROOT / "factorial"
N = 16
SIGNS = tuple(product((-1, 1), repeat=4))
ROLES = ("red", "blue", "removed", "minimum")
EFFECTS = (1, 1, -1, -1)
TRAIN = ("train-tiles", "train-box")
TEST = ("test-tiles", "test-box", "test-buttons")
ALL = TRAIN + TEST
SEED = 705421


def surplus(values):
    return sum(x * y for x, y in zip(values, EFFECTS, strict=True))


def edges():
    for role in range(4):
        for i, signs in enumerate(SIGNS):
            if signs[role] == -1:
                yield role, i, i ^ (8 >> role)


def validate_family(cube):
    if (
        len(cube) != 16
        or len(set(cube)) != 16
        or any(not 10 <= v <= 99 for row in cube for v in row)
    ):
        raise ValueError("Wrong family or numeric width")
    changes = [0] * 4
    steps = set()
    for role, i, j in edges():
        left, right = cube[i], cube[j]
        if [k for k in range(4) if left[k] != right[k]] != [role] or left[
            role
        ] >= right[role]:
            raise ValueError("Unmatched change")
        steps.add(right[role] - left[role])
        changes[role] += int((surplus(left) >= 0) != (surplus(right) >= 0))
    if changes != [3] * 4 or len(steps) != 1:
        raise ValueError("Unbalanced premise contrasts")


@cache
def families():
    used = set(earlier.tiles.rows())
    for items in earlier.data().values():
        used.update(items)
    layouts = [a.panel(s) for s in a.ALL]
    for previous in (a.r, prior.prior.cohort(), prior.stage().cohort()):
        layouts.extend(previous.panel(s) for s in a.TEST)
    used.update(
        earlier.tiles.quantities(case)
        for rows in layouts
        for case in rows
        if case.skill == q.MATH
    )
    out = {}
    for split, forms in enumerate((TRAIN, TEST)):
        rng = random.Random(SEED + split)
        cubes = []
        for index in range(N):
            step = (2 if split == 0 else 1) + 2 * (index % 2)
            deficit = (index // 2) % 2
            for _ in range(4000):
                x, y = rng.sample(range(21, 58), 2)
                removal = rng.randint(15, 31)
                center = (x, y, removal, x + y - removal + deficit)
                cube = tuple(
                    tuple(
                        v + step * side for v, side in zip(center, signs, strict=True)
                    )
                    for signs in SIGNS
                )
                if not used.isdisjoint(cube) or any(
                    not 10 <= v <= 99 for row in cube for v in row
                ):
                    continue
                validate_family(cube)
                cubes.append(cube)
                used.update(cube)
                break
            else:
                raise ValueError("Could not make a distinct family")
        for s in forms:
            out[s] = tuple(cubes)
    return out


@cache
def panel(s):
    if s not in ALL:
        raise ValueError("Unknown arithmetic panel")
    out = []
    for family, cube in enumerate(families()[s]):
        for i, nums in enumerate(cube):
            system, user = earlier.tiles.template(p.FRESH, nums)
            case = q.Case(q.MATH, family, i, system, user, q.answer(surplus(nums) >= 0))
            if s.endswith("-box"):
                case = p.reword(case)
            elif s.endswith("-buttons"):
                case = a.r.change(case)
            if earlier.tiles.quantities(case) != nums:
                raise ValueError("Changed numerical premise")
            out.append(case)
    return out


@cache
def requests(s):
    return q.first(panel(s))


@cache
def validate():
    forms = [requests(s) for s in ALL]
    if (
        any(len(v) != 16 * N for v in forms)
        or len({k for block in forms for k in block}) != len(ALL) * 16 * N
    ):
        raise ValueError("Duplicate paired input")
    for s in ALL:
        if sum(item.target == "YES" for item in panel(s)) != 8 * N:
            raise ValueError("Unbalanced answers")
    return digest(
        [checksum(SCRIPT), checksum(a.SCRIPT), checksum(earlier.SCRIPT), forms]
    )


@cache
def stage():
    v = isolated(a)
    v.ROOT, v.SCRIPT, v.native = ROOT, SCRIPT, a.native
    v.ALL, v.panel, v.validate, v.requests = ALL, panel, validate, requests
    return v


def states(s, d):
    import numpy as np

    if d not in a.DEPTHS:
        raise ValueError("Unknown depth")
    raw = np.memmap(
        stage().checked(s)[0], mode="r", dtype="<f4", shape=(16 * N, len(a.SITES), n.D)
    )
    return a.previous.fit.f.normalize(raw[:, a.DEPTHS.index(d)])


@cache
def teacher(s):
    if s not in TEST:
        raise ValueError("No teacher answers for training")
    v = isolated(p.ref)
    v.ROOT = ROOT / "teacher" / s
    v.panel = SimpleNamespace(
        SCRIPT=SCRIPT,
        panel=lambda: panel(s),
        first=q.first,
        advance=q.advance,
        score=q.score,
    )
    return v


def jobs():
    from campaign import Work

    prev = a.native.BUILD
    for s in ALL:
        dest = stage().marker(s)
        yield Work(
            "portable-exit-factorial-capture-" + s,
            dest,
            ("flock", ".local/factorial.lock", "python3", "-Bu", SCRIPT.name, s),
            (prev,),
        )
        prev = dest
    old = p.job()
    yield replace(
        old,
        key="portable-exit-factorial-teacher",
        marker=teacher(TEST[-1]).marker(p.ref.LONG),
        command=(*old.command[:-2], SCRIPT.name, "teacher"),
        requires=(prev,),
    )


def run(s):
    validate()
    if s in ALL:
        stage().run(s)
    elif s == "teacher":
        refs = list(map(teacher, TEST))
        if not all(v.marker(p.ref.LONG).is_file() for v in refs):
            model = p.ref.teach_large.LargeTeacher(context=1024, memory_fraction=0.695)
            for v in refs:
                v.ROOT.mkdir(parents=True, exist_ok=True)
                v.run(p.ref.LONG, model)
        for v in refs:
            v.checked(p.ref.LONG)
    else:
        raise ValueError("Unknown phase")


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
