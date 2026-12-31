"""Sealed within-format and boundary transfer of frozen two-channel adapters."""

import random
import sys
from functools import cache
from itertools import product
from pathlib import Path

import dense_switch_pair_trial as q
from binding_portable import checksum
from width_study import read

a, v = q.a, q.v
s, c, j, t = a.s, a.c, a.j, v.t
SCRIPT = Path(__file__)
ROOT = a.ROOT / "replication"
SEAL = ROOT / "frozen.json"
KINDS = ("repeat", "hundreds", "equal", "reword")
DIRECT = (t.WIDE, c.BASE, *a.MODES, c.RESET)
RESERVE = (c.BASE, "positive", c.RESET)
SIZE = 384


def generate(seed):
    rng = random.Random(seed)
    names = rng.sample([f"{a}{i}" for a in "BCDFGH" for i in range(10, 99)], 64)
    rows = []
    for kind in KINDS:
        for i in range(8):
            g = f"rep-{kind}-{i}"
            name, other = names.pop(), names.pop()
            threshold = (
                rng.randrange(12, 97) * 10
                if kind == "hundreds"
                else rng.randrange(48, 92)
            )
            distractor = rng.randrange(12, 35)
            lo = threshold - rng.randrange(1, 8)
            hi = threshold if kind == "equal" else threshold + rng.randrange(1, 8)
            for side, direction, code in product(range(2), range(2), s.CODES):
                x = (lo, hi)[side]
                if kind == "reword":
                    op = "at or above" if direction else "below"
                    text = f"Box {other} holds {distractor} liters. Box {name} holds {x} liters. Is the volume in box {name} {op} {threshold} liters?"
                    truth = (x >= threshold) == bool(direction)
                else:
                    text, truth = s.body(
                        "load",
                        i,
                        (name, other, None),
                        (threshold, (lo, hi), distractor),
                        side,
                        direction,
                    )
                if truth != (side == direction):
                    raise ValueError("The premise did not reverse the decision")
                yes, no = s.CODES[code]
                prompt = (
                    text
                    + f" Reply with {yes} for yes or {no} for no. Give only that answer."
                )
                rows.append(
                    s.Case(
                        f"{g}-{side}-{direction}-{code}",
                        g,
                        kind,
                        side,
                        direction,
                        code,
                        prompt,
                        yes if truth else no,
                    )
                )
    rng.shuffle(rows)
    if len({q.prompt for q in rows}) != SIZE or len({q.uid for q in rows}) != SIZE:
        raise ValueError("Duplicated cases")
    return {s.TEST: rows}


def spec():
    return {
        "driver": checksum(SCRIPT),
        "original": read(s.SEAL)["digest"],
        "files": read(a.READY)["digest"],
        "parent": t.deployment(t.WIDE)[1],
        "original_driver": checksum(s.SCRIPT),
        "generation": checksum(v.old.SCRIPT),
        "teacher": s.clock.g.live.model_id("teacher"),
        "reference_driver": checksum(a.f.teacher.SCRIPT),
        "kinds": list(KINDS),
    }


def deploy(m):
    return t.deployment(m) if m == t.WIDE else a.deployment(m)


@cache
def panel():
    x = j.d.previous.isolate(s)
    x.KINDS = KINDS
    x.ROOT, x.SEAL = ROOT, SEAL
    x.SIZES = {s.TEST: SIZE}
    x.generate, x.spec = generate, spec
    reader = x.study
    x.study = lambda file=SEAL: reader(file)
    return x


@cache
def student():
    iso = j.d.previous.isolate
    z = iso(v.old)
    z.s = panel()
    z.t = iso(t)
    z.t.deployment = deploy
    z.ROOT = ROOT / "student"
    z.ORDER, z.EXTENDED = DIRECT, RESERVE
    return z


@cache
def teacher():
    z = j.d.previous.isolate(a.f.teacher)
    z.s = panel()
    z.ROOT = ROOT / "teacher"
    return z


def seal():
    a.checked(verify=True)
    q.replay().stage().checked(c.RESET)
    panel().freeze()
    earlier = {q.prompt for qs in s.study().values() for q in qs}
    if any(r.prompt in earlier for r in panel().study()[s.TEST]):
        raise ValueError("Repeated training or evaluation prompts")


def jobs(mode):
    from campaign import Work

    z = student()
    if mode == "seal":
        yield Work(
            "forms-repeat-seal",
            SEAL,
            ("python3", "-B", SCRIPT.name, "seal"),
            (a.READY, q.replay().marker(c.RESET)),
        )
        return
    if mode == "teacher":
        yield Work(
            "forms-repeat-120b",
            teacher().marker(s.TEST),
            ("./vllm-run", "memory_watch.py", SCRIPT.name, "teacher"),
            (SEAL, z.marker(c.RESET)),
        )
        return
    for m in DIRECT if mode == v.SHORT else RESERVE:
        deps = [SEAL, a.READY]
        if m != t.WIDE:
            deps.append(z.marker(t.WIDE))
        if mode == v.LONG:
            deps.extend([z.marker(c.RESET), teacher().marker(s.TEST)])
        if m == c.RESET:
            deps.extend(
                z.marker(k, mode) for k in (DIRECT if mode == v.SHORT else RESERVE)[:-1]
            )
        dest = z.marker(m, mode)
        yield Work(
            "forms-repeat-" + dest.stem,
            dest,
            (*j.c.d.job().command[:-2], SCRIPT.name, mode, m),
            tuple(dict.fromkeys(deps)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        mode = sys.argv[1]
        if mode == "seal":
            seal()
        elif mode == "teacher":
            teacher().run()
        else:
            student().run(sys.argv[2], mode)
