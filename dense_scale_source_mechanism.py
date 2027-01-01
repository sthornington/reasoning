"""Causal tracing for a premature verdict triggered by an extra exhibit card."""

import math
import sys
from pathlib import Path

import dense_scale_source_mechanism_native as native
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c = native.card
f, j = c.f, c.j
SCRIPT = Path(__file__)
ROOT = native.ROOT
COUNT = 2 * c.ROWS
DUP = tuple(range(0, COUNT, 24))
REC = c.s.REC
POSITIONS = {"first": 1, "last": 3}
VERDICT = tuple(c.states.WORDS[k][0] for k in (c.states.YES, c.states.NO))


def marker(layer, pos):
    if layer not in native.LAYERS or pos not in POSITIONS:
        raise ValueError("Wrong probe")
    return ROOT / (pos + "-" + str(layer) + ".json")


def pairs(pos):
    tokens = c.checked_tokens()
    out = []
    for i in range(POSITIONS[pos], len(tokens), 5):
        a, b = tokens[i : i + 2]
        diff = [k for k, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        if not diff or min(diff) <= a.index(3) or max(diff) >= a.index(4):
            raise ValueError("Wrong changed region")
        out.append(a + b)
    if len(out) != COUNT:
        raise ValueError("Wrong panel")
    return out


def config(layer, pos):
    marker(layer, pos)
    return {
        "driver": checksum(SCRIPT),
        "which": [layer, pos],
        "inputs": digest(pairs(pos)),
        "native": native.checked(),
        "endpoint": read(c.READY)["digest"],
        "base": f.deployment(f.ZERO)[1],
    }


def decode(path, pos):
    block = REC.size * 8
    if path.stat().st_size != block * (COUNT + len(DUP)):
        raise ValueError("Missing score")
    blob = path.read_bytes()
    for j, i in enumerate(DUP, COUNT):
        if blob[i * block : (i + 1) * block] != blob[j * block : (j + 1) * block]:
            raise ValueError("Repeat changed")
    original = c.winners()
    out = []
    for i in range(COUNT):
        row = []
        for k in range(8):
            lookup, end, winner, top = REC.unpack_from(blob, i * block + k * REC.size)
            if (
                not all(map(math.isfinite, (lookup, end, winner, top)))
                or not winner.is_integer()
                or winner not in range(131072)
                or max(lookup, end) > top
                or (winner in c.s.SOURCES and top != lookup)
                or (winner in VERDICT and top != end)
            ):
                raise ValueError("Invalid scores")
            row.append((lookup - end, int(winner)))
        off = 5 * i + POSITIONS[pos]
        if [row[0][1], row[-1][1]] != original[off : off + 2]:
            raise ValueError("Different original winner")
        out.append(row)
    return out


def checked(layer, pos, file=None):
    path = marker(layer, pos)
    doc = j.c.load(file or path, config(layer, pos))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 2400:
        raise ValueError("Unverified swap")
    return decode(raw, pos)


def run(layer, pos):
    path = marker(layer, pos)
    if path.exists():
        return checked(layer, pos)
    cfg = config(layer, pos)
    width, ref, paths = f.deployment(f.ZERO)
    seq = pairs(pos)
    f.d.tr.r.t.a.verify(ref, paths)
    raw, sec = f.v.c.base.native.execute(
        width, paths, seq + [seq[i] for i in DUP], native.EXE, path, extra=(str(layer),)
    )
    f.d.tr.r.t.a.verify(ref, paths)
    doc = {"sha": checksum(raw), "seconds": sec}
    raw.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg, doc, lambda file: checked(layer, pos, file))
    print("Verified card swaps", layer, pos, COUNT, round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    for pos in POSITIONS:
        deps = [native.BUILD, c.READY]
        for layer in native.LAYERS:
            path = marker(layer, pos)
            yield Work(
                "source-mechanism-" + pos + "-" + str(layer),
                path,
                (*j.c.d.job().command[:-2], SCRIPT.name, str(layer), pos),
                tuple(deps),
            )
            deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(int(sys.argv[1]), sys.argv[2])
