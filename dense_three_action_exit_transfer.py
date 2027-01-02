"""Score locked mentor and surgery files on the same independent states, including rollback."""

import math
import struct
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_action_exit_replay as e
import dense_three_action_exit_surgery as surgery
from binding_portable import checksum
from width_study import read

m = surgery.m
SCRIPT = Path(__file__)
a, n, f, p, q = m.a, m.n, m.f, m.p, m.q
ROOT = m.ROOT / "replay"
RESTORE = "restore"


def arms(d):
    if d not in a.DEPTHS:
        raise ValueError("Unknown depth")
    return (m.BASE, *(m.EDITS if d in m.DEPTHS else ()), *surgery.ARMS, RESTORE)


KEYS = tuple((d, arm) for d in a.DEPTHS for arm in arms(d))


def head(d, arm):
    if arm not in arms(d):
        raise ValueError("Unseen projection")
    if arm in (RESTORE, m.BASE):
        return f.head(d, m.BASE)
    return surgery.head(d, arm) if arm in surgery.ARMS else m.head(d, arm)


def marker(s):
    if s not in a.TEST:
        raise ValueError("Evaluation requires new cases")
    return ROOT / (s + ".json")


def config(s):
    marker(s)
    e.checked(s)
    m.checked()
    surgery.checked()
    return {
        "script": checksum(SCRIPT),
        "models": [
            read(file)["digest"] for file in (m.DONE, surgery.DONE, e.marker(s))
        ],
        "original": checksum(e.SCRIPT),
        "size": len(KEYS),
    }


def scalar_verify(s, d, arm, block, src):
    row = struct.Struct(f"<{n.D + 1}f")
    vec = struct.Struct(f"<{n.D}f")
    coeff = list(row.iter_unpack(head(d, arm).read_bytes()[4:]))
    if len(coeff) != n.K:
        raise ValueError("Wrong number of actions")
    for i in (13, 177, 319):
        src.seek((len(a.SITES) * i + a.DEPTHS.index(d)) * vec.size)
        u = vec.unpack(src.read(vec.size))
        length = math.sqrt(sum(x * x for x in u))
        pred = n.FLOATS.unpack_from(block, n.FLOATS.size * i)
        for w, value in zip(coeff, pred, strict=True):
            ref = (
                math.fsum(x * y for x, y in zip(u, w[:-1], strict=True)) / length
                + w[-1]
            )
            if not math.isfinite(value) or abs(ref - value) > 1e-8:
                raise ValueError("Invalid score on scalar playback")


@cache
def checked(s, file=None):
    dest = marker(s)
    path = dest.with_suffix(".bin")
    sha = n.STORE.load(file or dest, config(s))
    span = 384 * n.FLOATS.size
    if path.stat().st_size != len(KEYS) * span or checksum(path) != sha:
        raise ValueError("Partial scores")
    data = path.read_bytes()
    base = e.marker(s).with_suffix(".bin").read_bytes()
    out = {}
    with a.checked(s)[0].open("rb") as src:
        for j, (d, arm) in enumerate(KEYS):
            block = data[span * j : span * (j + 1)]
            if arm in (m.BASE, RESTORE):
                pos = e.KEYS.index((d, m.BASE))
                if block != base[pos * span : (pos + 1) * span]:
                    raise ValueError("Original projection failed to reproduce")
                if arm == RESTORE:
                    continue
            scalar_verify(s, d, arm, block, src)
            turns = [f.c.orig.act(row) for row in n.FLOATS.iter_unpack(block)]
            out[d, arm] = e.trial.play(a.panel(s), turns)
    return out


def compute(s):
    import numpy as np

    data = []
    for d in a.DEPTHS:
        x = a.states(s, d)
        for arm in arms(d):
            buf = head(d, arm).read_bytes()
            if len(buf) != n.HEAD or struct.unpack_from("<i", buf)[0] != d - 1:
                raise ValueError("Unexpected deployed depth")
            w = (
                np.frombuffer(buf, dtype="<f4", offset=4)
                .reshape(n.K, n.D + 1)
                .astype(float)
            )
            y = m.predict(x, w)
            if not np.isfinite(y).all():
                raise ValueError("Nonfinite estimates")
            data.append(y.astype("<f8").tobytes())
    return b"".join(data)


def run(s):
    dest = marker(s)
    if dest.exists():
        return checked(s)
    cfg = config(s)
    raw = compute(s)
    if raw != compute(s):
        raise ValueError("Repeatability failure")
    ROOT.mkdir(parents=True, exist_ok=True)
    data = dest.with_suffix(".bin")
    data.write_bytes(raw)
    n.STORE.save(dest, cfg, checksum(data), lambda path: checked(s, path))
    print("Verified cross-fit and intervention scores", s, len(KEYS), flush=True)


def jobs():
    yield m.job()
    yield surgery.job()
    old = m.job()
    for s in a.TEST:
        yield replace(
            old,
            key="portable-exit-distill-" + s,
            marker=marker(s),
            command=(*old.command[:-1], SCRIPT.name, s),
            requires=(m.DONE, surgery.DONE, e.marker(s)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
