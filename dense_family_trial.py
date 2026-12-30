"""Test source necessity and its complement on the same document pairs."""

import math
import os
import random
import sys
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import dense_family_fit as f
import dense_resident_trial as v
from binding_portable import checksum
from skills_probe import digest
from width_study import read

h, c, m = f.f.h, f.f.t.c, f.m
SEED = 376203
TEACHER = "teacher"
ROOT = f.ROOT / "trial"
SEAL = ROOT / "registration.json"
N = 256
OLD = 576


def marker(k):
    if k != TEACHER:
        f.path(k)
    return ROOT / (k + ".json")


def challenge():
    rng = random.Random(SEED)
    names = rng.sample(c.NAMES, 16)
    ids = rng.sample(range(1000, 10000), 16)
    rows = []
    for j in range(16):
        noun = ("catalog", "ledger")[j % 2]
        a, b = names[2 * (j // 2) : 2 * (j // 2) + 2]
        flip = rng.randrange(4)
        for order in (0, 1):
            for enough in (False, True):
                for i in range(4):
                    need = (a, b)[(i ^ flip) % 2]
                    have = (a, b)[(i ^ flip) // 2]
                    facts = [
                        f"Your task requires only the complete {noun} for {need}.",
                        f"You have only the complete {noun} for {have}.",
                    ]
                    if order:
                        facts.reverse()
                    ask = (
                        "Do you already have all the material required for this task?"
                        if enough
                        else f"Do you need to obtain another {noun} to complete this task?"
                    )
                    text = " ".join([f"File {ids[j]}.", *facts, ask])
                    rows.append(c.Item("lookup", text, (need == have) == enough))
    return rows


def registration():
    rows = challenge()
    older = v.v.earlier.rows() + f.c.training()

    def body(q):
        return q.prompt.split(". ", 1)[1]

    prompts = {body(q) for q in rows}
    if len(prompts) != N or prompts.intersection(body(q) for q in older):
        raise ValueError("Repeated cases")
    return {
        "seed": SEED,
        "program": checksum(Path(__file__)),
        "system": c.SYSTEM,
        "prompts": digest([asdict(q) for q in rows]),
        "old": digest([q.prompt for q in older]),
        "weights": read(f.DONE)["digest"],
        "prior": read(v.marker(f.r.RESET))["digest"],
    }


def sealed(file=SEAL):
    data = read(file)
    if data != registration():
        raise ValueError("Changed intervention plan")
    return data


def register():
    if SEAL.exists():
        return sealed()
    from inquiry import write

    ROOT.mkdir(parents=True, exist_ok=True)
    f.checked()
    tmp = SEAL.with_suffix(".pending")
    write(tmp, registration())
    sealed(tmp)
    tmp.replace(SEAL)
    print("Registered document pairs", N, flush=True)


def config(k):
    info = {"key": k, "registration": digest(sealed())}
    if k == TEACHER:
        return dict(info, engine=h.config(), batch=h.s.BATCH, mode="ordinary")
    identity = f.checked()[k]["sha256"] if k in f.DOMAINS else v.identity(k)
    return dict(
        info,
        adapter=identity,
        model=f.f.net.config(v.v.BASE),
        exe=checksum(f.f.net.n.EXE),
    )


def checked(k, file=None):
    data = m.load(file or marker(k), config(k))
    if not 0 < data["seconds"] < 1e6:
        raise ValueError("Invalid runtime")
    rows = data["rows"]
    if k == TEACHER:
        if len(rows) != N or any(
            type(n) is not int
            or not 1 <= n <= h.BUDGET
            or type(done) is not bool
            or type(closed) is not bool
            or a not in ("YES", "NO", "")
            or a
            and not (done and closed)
            for a, n, done, closed in rows
        ):
            raise ValueError("Invalid reference")
    else:
        if len(rows) != N + OLD or any(
            len(s) != len(f.f.net.a.IDS) or not all(map(math.isfinite, s))
            for _, _, s in rows
        ):
            raise ValueError("Incomplete diagnostic")
        if k not in f.DOMAINS:
            previous = read(v.marker(k))
            if (
                digest(previous["data"]) != previous["digest"]
                or previous["config"]["adapter"] != checksum(f.path(k))
                or rows[:OLD] != previous["data"]["rows"]
            ):
                raise ValueError("Changed prior decisions")
        if k != f.r.PAD:
            original = read(marker(f.r.PAD))
            if (
                digest(original["data"]) != original["digest"]
                or [r[0] for r in original["data"]["rows"]] != [r[0] for r in rows]
                or (k == f.r.RESET and rows != original["data"]["rows"])
            ):
                raise ValueError("Unpaired scores or failed restoration")
    return data


def run(k):
    dest = marker(k)
    if dest.exists():
        return checked(k)
    cfg = config(k)
    fresh = challenge()
    if k == TEACHER:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from teach_large import LargeTeacher

        engine = LargeTeacher(context=1536, memory_fraction=0.695, residuals=True)
        start = monotonic()
        rows = []
        for j in range(0, N, h.s.BATCH):
            part, _ = h.produce(engine, fresh[j : j + h.s.BATCH])
            rows.extend(part)
            print("Independent teacher replies", len(rows), flush=True)
        data = {"rows": rows, "seconds": monotonic() - start}
    else:
        data = f.p.execute(v.v.earlier.rows() + fresh, f.path(k), False, dest)
    m.save(dest, cfg, data, lambda tmp: checked(k, tmp))
    print("Verified family test", k, len(data["rows"]), flush=True)


def jobs():
    from campaign import Work

    yield f.job()
    yield Work(
        "resident-family-register",
        SEAL,
        ("python3", "dense_family_trial.py", "register"),
        (f.DONE, v.marker(f.r.RESET)),
    )
    prev = SEAL
    for k in f.ORDER:
        yield Work(
            "resident-family-" + k,
            marker(k),
            (*f.f.net.n.job().command[:-1], "dense_family_trial.py", k),
            (prev,),
        )
        prev = marker(k)
    yield Work(
        "resident-family-teacher",
        marker(TEACHER),
        ("./vllm-run", "memory_watch.py", "dense_family_trial.py", TEACHER),
        (SEAL,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "register":
            register()
        else:
            run(sys.argv[1])
