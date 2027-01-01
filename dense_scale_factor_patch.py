"""Apply four orthogonal corrections to the layer 22 residual, one at a time."""

import math
import struct
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import dense_scale_factor_native as native
from binding_portable import checksum
from dense_switch_fit import response
from skills_probe import digest
from width_study import read

tr, a = native.tr, native.a
SCRIPT = Path(__file__)
FILES = ("joint7", "residual7", "joint14")
PANELS = tr.trial.PRIMARY
N = 384
REPEATS = tuple(range(0, N, 48))
VEC = struct.Struct(f"<{tr.f.W}f")
REC = struct.Struct("<10fi")
SITE = 45
BASE = a.REF


def marker(m, name):
    if m not in FILES or name not in PANELS:
        raise ValueError("Unregistered layer intervention")
    return native.ROOT / (m + "-" + name + ".json")


def groups(qs):
    by = {}
    for i, q in enumerate(qs):
        key = (q.group, q.code)
        coord = q.side, q.direction
        cells = by.setdefault(key, {})
        if coord in cells or response(q, q.answer) != (
            1 if q.side == q.direction else -1
        ):
            raise ValueError("Duplicate or changed target")
        cells[coord] = i
    order = ((0, 0), (0, 1), (1, 0), (1, 1))
    if not by or any(set(cells) != set(order) for cells in by.values()):
        raise ValueError("Incomplete premise by instruction sets")
    return [[cells[k] for k in order] for cells in by.values()]


def offset(name):
    return sum(len(tr.questions(k)) for k in tr.PANEL[: tr.PANEL.index(name)])


def corrections(x, y):
    # x and y contain the four crossed inputs in the recipient and donor.
    if len(x) != 4 or len(y) != 4:
        raise ValueError("Incomplete states")
    diff = [
        tuple(b - a0 for a0, b in zip(u, v, strict=True))
        for u, v in zip(x, y, strict=True)
    ]
    coeff = [
        tuple(
            0.25 * (i * b0 + j * b1 + k * b2 + l * b3)
            for b0, b1, b2, b3 in zip(*diff, strict=True)
        )
        for i, j, k, l in a.H
    ]
    for slot, (recipient, donor) in enumerate(zip(x, y, strict=True)):

        def changed(k, sign=1, slot=slot, recipient=recipient):
            scale = sign * a.H[k][slot]
            return tuple(
                v + scale * d for v, d in zip(recipient, coeff[k], strict=True)
            )

        yield [recipient, *(changed(k) for k in range(4)), changed(3, -1), donor]


def trace(m):
    return tr.stage().marker(m).with_suffix(".bin")


def prepare(file, m, name):
    stride = tr.c.trace.stride(tr.c.W)
    start = offset(name)
    recorded = [None] * N

    def rows(h, ids):
        out = []
        for i in ids:
            h.seek((start + i) * stride + SITE * VEC.size)
            out.append(VEC.unpack(h.read(VEC.size)))
        return out

    with trace(m).open("rb") as x, trace(BASE).open("rb") as y:
        for group in groups(tr.questions(name)):
            x0, y0 = rows(x, group), rows(y, group)
            for i, vecs in zip(group, corrections(x0, y0), strict=True):
                recorded[i] = b"".join(VEC.pack(*v) for v in vecs)
    if len({len(z) for z in recorded}) != 1 or len(recorded[0]) != 7 * VEC.size:
        raise ValueError("Missing vectors")
    for i in (*range(N), *REPEATS):
        file.write(recorded[i])
    file.flush()
    return checksum(Path(file.name))


def decode(raw, baseline, repeats=REPEATS):
    size = REC.size * len(native.ARMS)
    n = len(baseline)
    if len(raw) != size * (n + len(repeats)):
        raise ValueError("Incomplete layer replay")
    chunks = [raw[i : i + size] for i in range(0, len(raw), size)]
    if any(chunks[n + j] != chunks[i] for j, i in enumerate(repeats)):
        raise ValueError("Repetition changed")
    records = []
    token_ids = tr.c.trace.x.TARGETS
    for packet, old in zip(chunks[:n], baseline, strict=True):
        if (
            packet[: REC.size] != packet[REC.size : 2 * REC.size]
            or packet[: REC.size] != packet[-REC.size :]
            or packet[: REC.size - 4] != tr.c.trace.REC.pack(*old)
        ):
            raise ValueError("Prior, self or rollback scores changed")
        line = []
        for z in REC.iter_unpack(packet):
            winners = (token_ids[4], token_ids[5], int(z[8]))
            if (
                not all(map(math.isfinite, z))
                or z[8] not in range(131072)
                or z[8] in token_ids[4:6]
                or z[10] not in winners
                or max(z[:4] + z[6:8]) > z[9]
            ):
                raise ValueError("Bad scores")
            scores = dict(zip(winners, (z[4], z[5], z[9]), strict=True))
            if z[10] != max(winners, key=lambda i: (scores[i], -i)) or any(
                scores[i] != z[token_ids.index(i)] for i in winners if i in token_ids
            ):
                raise ValueError("Bad vocabulary winner")
            line.append(list(z))
        records.append(line)
    return records


def config(m, name):
    return {
        "script": checksum(SCRIPT),
        "analysis": read(a.READY)["digest"],
        "binary": native.built(),
        "mode": m,
        "panel": name,
        "inputs": digest(tr.inputs()[name]),
        "groups": digest(groups(tr.questions(name))),
        "traces": [read(tr.stage().marker(k))["digest"] for k in (m, BASE)],
        "file": tr.deployment(m)[1],
    }


def baseline(m, name, verify=False):
    data = tr.stage().checked(m, verify=verify)
    start = offset(name)
    if len(tr.questions(name)) != N or len(tr.inputs()[name]) != N:
        raise ValueError("Changed panel length")
    return data["rows"][start : start + N]


def checked(m, name, path=None):
    dest = marker(m, name)
    doc = tr.j.c.load(path or dest, config(m, name))
    raw = dest.with_suffix(".bin")
    if (
        checksum(raw) != doc["hash"]
        or not 0 < doc["seconds"] < 3600
        or len(doc["patch"]) != 64
    ):
        raise ValueError("Modified run")
    return decode(raw.read_bytes(), baseline(m, name))


def run(m, name):
    dest = marker(m, name)
    if dest.is_file():
        return checked(m, name)
    cfg = config(m, name)
    a.checked()
    tr.stage().checked(BASE, verify=True)
    old = baseline(m, name, verify=True)
    w, ref, paths = tr.deployment(m)
    tr.r.t.a.verify(ref, paths)
    ids = tr.inputs()[name]
    with NamedTemporaryFile(dir=native.ROOT) as replacement:
        patch = prepare(replacement, m, name)
        tmp, sec = tr.c.base.native.execute(
            w,
            paths,
            ids + [ids[k] for k in REPEATS],
            native.EXE,
            dest,
            extra=(replacement.name,),
        )
        if checksum(Path(replacement.name)) != patch:
            raise ValueError("Changed replacements")
    decode(tmp.read_bytes(), old)
    tr.r.t.a.verify(ref, paths)
    raw = dest.with_suffix(".bin")
    tmp.replace(raw)
    doc = {"hash": checksum(raw), "seconds": sec, "patch": patch}
    tr.j.c.save(dest, cfg, doc, lambda f: checked(m, name, f))
    print("Verified layer 22 replay", m, name, len(ids), round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    yield native.job()
    deps = [native.BUILD, a.READY]
    for m in FILES:
        for name in PANELS:
            dest = marker(m, name)
            yield Work(
                "factor-layer-" + m + "-" + name,
                dest,
                (*tr.j.c.d.job().command[:-2], SCRIPT.name, m, name),
                tuple(deps),
            )
            deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
