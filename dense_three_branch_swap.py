"""Measure independent forced choices and swap sensitivity without the evidence controller."""

import math
import os
import struct
import subprocess
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_preference_native as native
from binding_portable import checksum
from memory_watch import prepare_student
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
z = native.z
q, fit, plan = z.panel, z.fit, z.plan
ROOT = native.ROOT / "exchange"
ON, OFF, RESET = ARMS = ("adapter", "body", "restore")
MODELS = (plan.BASE, "joint64", "single64", "joint32", "single32")
ROW = struct.Struct("<9f")
STATS = struct.Struct("<dd")
N = 408
PAIRS = q.N * len(q.SKILLS)
COUNT = PAIRS * (native.LAYERS + 1) * 2 + 3 * q.N
STORE = z.teacher.STORE


def marker(c, a):
    if c not in MODELS or a not in ARMS:
        raise ValueError("Unknown preference test")
    return ROOT / c / (a + ".json")


def encode(pair):
    s, u = pair
    return z.trial.prior.cap.old.old.ids({"system": s, "user": u})


@cache
def groups():
    cases = q.panel()
    both = []
    solo = []
    for i in range(0, len(cases), 2):
        a, b = cases[i : i + 2]
        if a.skill != b.skill or a.pair != b.pair or a.target == b.target:
            raise ValueError("Broken pair")
        curr = [encode(q.follow(r) if r.move else (r.system, r.user)) for r in (a, b)]
        both.append(curr)
    for skill in (q.PLAY, q.SEARCH, q.SEARCH):
        for r in cases:
            if r.skill == skill and r.version == 0:
                prefix = encode((r.system, r.user))
                if len(solo) >= 2 * q.N:
                    prefix += list(b" LOOKUP")
                solo.append([prefix])
    rows = both + solo
    if (
        len(both) != PAIRS
        or sum(map(len, rows)) != N
        or len({tuple(row) for group in rows for row in group}) != N
    ):
        raise ValueError("Bad preference inputs")
    return rows


def request():
    lines = [str(N)]
    for group in groups():
        lines.append(str(len(group)))
        for row in group:
            lines.append(" ".join(map(str, [len(row), *row])))
    return "\n".join(lines) + "\n"


def config(c, a):
    return {
        "script": checksum(SCRIPT),
        "probe": checksum(native.SCRIPT),
        "input": digest(groups()),
        "questions": digest(q.panel()),
        "panel": checksum(q.SCRIPT),
        "source": read(z.export.READY)["digest"],
        "native": native.native.built(),
        "model": z.export.engine().deployment(c)[1],
        "choice_ids": list(native.TOKENS),
        "condition": a,
        "body": c,
        "reference": read(z.marker(c, fit.RESET))["digest"],
    }


def validate_ids(ids, c):
    if (
        len(ids) != N
        or len(set(map(tuple, ids))) != N
        or any(
            not 6 < len(t) < 488 or t[:2] != [1, 17] or min(t) < 0 or max(t) >= 131072
            for t in ids
        )
    ):
        raise ValueError("Missing unique prefixes")
    mapping = dict(
        zip((tuple(t) for group in groups() for t in group), ids, strict=True)
    )
    same = [mapping[tuple(encode(t))] for t in q.first(q.panel())]
    if same != z.checked(c, fit.RESET)[5][: len(same)]:
        raise ValueError("Independent prompts changed")
    suffix = None
    for a, b in zip(ids[-2 * q.N : -q.N], ids[-q.N :], strict=True):
        if len(b) <= len(a) or b[: len(a)] != a:
            raise ValueError("Changed lookup instruction")
        if suffix is None:
            suffix = b[len(a) :]
        if b[len(a) :] != suffix:
            raise ValueError("Variable selection prefix")


def decode(buf):
    if len(buf) != COUNT * ROW.size + STATS.size:
        raise ValueError("Incomplete probe")
    sec, rss = STATS.unpack_from(buf, COUNT * ROW.size)
    if not 0 < sec < 7200 or not 0 < rss < 1e9:
        raise ValueError("Invalid time or memory")
    data = list(ROW.iter_unpack(buf[: -STATS.size]))
    for top, peak, *v in data:
        if not (
            0 <= top < 131072
            and top == int(top)
            and all(map(math.isfinite, [peak, *v]))
            and max(v) <= peak
        ):
            raise ValueError("Invalid logit")
        if top in native.TOKENS and v[native.TOKENS.index(top)] != peak:
            raise ValueError("Wrong vocabulary")
    n = 2 * (native.LAYERS + 1)
    pairs = []
    for i in range(0, n * PAIRS, n):
        a = data[i : i + n : 2]
        b = data[i + 1 : i + n : 2]
        if (a[-1], b[-1]) != (b[0], a[0]):
            raise ValueError("Last-layer exchange failed")
        pairs.append((a, b))
    return pairs, data[n * PAIRS :], sec, rss / 1024


def paths(c, a):
    return [marker(c, a).with_suffix(s) for s in (".bin", ".ids")]


def hashes(c, a):
    return [checksum(p) for p in paths(c, a)]


@cache
def checked(c, a, file=None):
    expected = STORE.load(file or marker(c, a), config(c, a))
    raw, ids = paths(c, a)
    if expected != hashes(c, a):
        raise ValueError("Changed preference material")
    validate_ids(
        [list(map(int, line.split())) for line in ids.read_text().splitlines()], c
    )
    data = decode(raw.read_bytes())
    if a != ON and ids.read_bytes() != paths(c, ON)[1].read_bytes():
        raise ValueError("Different conditions")
    if c != plan.BASE and ids.read_bytes() != paths(plan.BASE, ON)[1].read_bytes():
        raise ValueError("Different input models")
    if a == RESET and checked(c, ON)[:2] != data[:2]:
        raise ValueError("Adapter rollback failed")
    return data


def run(c, a):
    dest = marker(c, a)
    if dest.is_file():
        return checked(c, a)
    cfg = config(c, a)
    dest.parent.mkdir(exist_ok=True, parents=True)
    lib = z.trial.stage.b.d.source.f.v.c.base.native.c.trace.v.layer_runtime.DEST
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(lib) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    tmp = dest.with_suffix(".partial")
    log = dest.with_suffix(".log")
    mode = "off" if a == OFF else "on"
    with z.export.engine().active(c) as files, log.open("wb") as out:
        prepare_student([SCRIPT.name])
        subprocess.run(
            [native.native.EXE, *files, tmp, "4", mode],
            input=request(),
            text=True,
            stderr=out,
            env=env,
            check=True,
        )
    if "offloaded 16/16 layers to GPU" not in log.read_text(errors="replace"):
        raise ValueError("No GPU")
    raw, ids = paths(c, a)
    Path(str(tmp) + ".ids").replace(ids)
    tmp.replace(raw)
    STORE.save(dest, cfg, hashes(c, a), lambda f: checked(c, a, f))
    print("Verified preference trial", c, a, N, COUNT, flush=True)


def jobs():
    yield native.job()
    starter = z.trial.prior.job()
    for c in MODELS:
        deps = [native.native.BUILD, z.marker(c, fit.RESET)]
        if c != plan.BASE:
            deps.append(marker(plan.BASE, ON))
        for a in ARMS:
            dest = marker(c, a)
            yield replace(
                starter,
                key=f"branch-swap-{c}-{a}",
                marker=dest,
                command=(*starter.command[:-2], SCRIPT.name, c, a),
                requires=tuple(deps),
            )
            deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
