"""Replicate a fitted invariance on new shelves and recheck previous successes."""

import sys
from functools import cache
from pathlib import Path

import dense_three_nuisance as f
from binding_portable import checksum
from skills_probe import digest
from width_study import read

x, b, c, j = f.x, f.b, f.c, f.j
s, t = x.s, x.t
ROOT = f.ROOT / "replicate"
SEAL = ROOT / "seed.json"
SCRIPT = Path(__file__)


def spec():
    return {
        **x.spec(),
        "driver_replicate": checksum(SCRIPT),
        "generator": checksum(x.SCRIPT),
        "fit": read(f.READY)["digest"],
        "seen": read(x.SEAL)["digest"],
    }


@cache
def stage():
    z = j.d.previous.isolate(x)
    z.ROOT, z.SEAL, z.SCRIPT, z.spec = ROOT, SEAL, SCRIPT, spec
    z.ORDER = f.ORDER
    original = z.questions

    @cache
    def questions():
        seen = {q.prompt for q in x.questions()}
        result = original()
        if any(q.prompt in seen for q in result):
            raise ValueError("Repeated shelf prompt")
        return result

    z.questions = questions
    return z


@cache
def ids():
    seq = stage().ids() + c.test_ids()
    fit = {tuple(p) for p in x.ids()}
    if (
        len(seq) != 864
        or len({tuple(v) for v in seq}) != 864
        or any(tuple(v) in fit for v in seq)
    ):
        raise ValueError("Repeated fitting sequence")
    return seq


def config(key):
    return {
        "driver": checksum(SCRIPT),
        "fit": read(f.READY)["digest"],
        "arm": key,
        "prefixes": digest(ids()),
        "model": f.deployment(key)[1],
        "comparison": read(c.marker(c.BOTH))["digest"],
        "seal": read(SEAL)["digest"],
        "reference": b.config(b.FRESH, b.MAIN),
    }


def checked(key, file=None):
    path = stage().marker(key)
    doc = j.c.load(file or path, config(key))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Bad replication")
    out = b.parse(raw.read_bytes(), len(ids()))
    if key == f.PRIOR and out[0][x.N :] != c.checked(c.BOTH)[0]:
        raise ValueError("Prior comparison no longer reproduces")
    if key == f.RESET and out[0] != checked(f.PRIOR)[0]:
        raise ValueError("Changed rollback")
    return out


def run(key):
    path = stage().marker(key)
    if path.is_file():
        return checked(key)
    cfg = config(key)
    size, ref, files = f.deployment(key)
    verify = c.tr.r.t.a.verify
    verify(ref, files)
    seq = ids()
    raw, sec = b.d.source.f.v.c.base.native.execute(
        size,
        files,
        seq + [seq[i] for i in b.d.source.repeats(len(seq))],
        b.EXE,
        path,
        extra=(b.vector(b.MAIN),),
    )
    verify(ref, files)
    doc = {"sha": checksum(raw), "seconds": sec}
    raw.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg, doc, lambda file: checked(key, file))
    print("Verified shelf replication", key, len(seq), round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    z = stage()
    args = (*j.c.d.job().command[:-2], SCRIPT.name)
    yield f.job()
    yield Work(
        "shelf-replication-seal",
        SEAL,
        ("python3", "-B", SCRIPT.name, "seal"),
        (f.READY, x.SEAL),
    )
    ref = z.study().student().marker(t.REF, t.DIRECT)
    yield Work(
        "shelf-replication-wide", ref, (*args, t.REF), (SEAL, c.marker(c.RESTORE))
    )
    deps = [SEAL, ref]
    for key in f.ORDER:
        path = z.marker(key)
        yield Work("shelf-replication-" + key, path, (*args, key), tuple(deps))
        deps.append(path)
    yield Work(
        "shelf-replication-teacher",
        z.study().teacher().marker(s.TEST),
        ("./vllm-run", "memory_watch.py", SCRIPT.name, t.TEACHER),
        tuple(deps),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        key = sys.argv[1]
        z = stage()
        if key == "seal":
            f.checked(verify=True)
            z.seal()
        elif key == t.REF:
            z.questions()
            z.study().student().run(t.REF, t.DIRECT)
        elif key == t.TEACHER:
            z.questions()
            z.study().teacher().run()
        else:
            run(key)
