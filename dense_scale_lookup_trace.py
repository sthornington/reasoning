"""Measure held-out decision states and layer 24 training-pair interventions."""

import math
import struct
import sys
from pathlib import Path

import dense_scale_inherit_capture as previous
import dense_scale_lookup_native as native
import dense_scale_source_mechanism as earlier
from binding_portable import checksum
from skills_probe import digest
from width_study import read

p = native.p
f, j = p.f, p.j
WIDE, SMALL = f.ZERO, previous.SMALL
SIZES = WIDE, SMALL
TRAIN, TEST, SWAP = p.TRAIN, p.TEST, "donor"
SCRIPT = Path(__file__)
REC = struct.Struct("<6f")
FEATURES = 8448 + 2816
FULL = REC.size + 4 * FEATURES
BLOCK = 8 * earlier.REC.size


def base(size):
    if size not in SIZES:
        raise ValueError("Unknown deployment")
    return f.deployment(WIDE) if size == WIDE else f.d.tr.deployment(SMALL)


def marker(size, part):
    if size not in SIZES or part not in (TRAIN, TEST, SWAP):
        raise ValueError("Unexpected experiment")
    return p.ROOT / size / (part + ".json")


def pairs():
    seq = p.validate_ids()
    return [x[1] + x[2] for x in seq[: p.COUNT]]


def config(size, part):
    return {
        "driver": checksum(SCRIPT),
        "part": part,
        "files": base(size)[1],
        "samples": digest(pairs() if part == SWAP else p.samples(part)),
        "program": earlier.native.checked() if part == SWAP else native.checked(),
        "inputs": read(p.TOK)["digest"],
    }


def duplicates(n):
    return list(range(0, n, 32))


def validate(raw, n, stride):
    extra = duplicates(n)
    if len(raw) != (n + len(extra)) * stride:
        raise ValueError("Incomplete measurement")
    for k, i in enumerate(extra, n):
        if raw[i * stride : (i + 1) * stride] != raw[k * stride : (k + 1) * stride]:
            raise ValueError("Unstable record")


def scores(raw, n, keep):
    stride = FULL if keep else REC.size
    validate(raw, n, stride)
    rows = []
    for i in range(n):
        vals = REC.unpack_from(raw, i * stride)
        win, top = vals[-2:]
        if (
            not all(map(math.isfinite, vals))
            or not win.is_integer()
            or not 0 <= win < 131072
            or max(vals[:4]) > top
            or (win in p.GOLD and vals[p.GOLD.index(win)] != top)
        ):
            raise ValueError("Unexpected action scores")
        rows.append(vals)
    return rows


def donors(raw, rows):
    validate(raw, p.COUNT, BLOCK)
    margins = []
    for i in range(p.COUNT):
        y = [
            earlier.REC.unpack_from(raw, i * BLOCK + k * earlier.REC.size)
            for k in range(8)
        ]
        for rec in y:
            if (
                not all(map(math.isfinite, rec))
                or max(rec[:2]) > rec[-1]
                or not rec[2].is_integer()
                or not 0 <= rec[2] < 131072
            ):
                raise ValueError("Invalid donor")
        for endpoint, ref in zip(
            [y[0], y[-1]], rows[i * 3 + 1 : i * 3 + 3], strict=True
        ):
            if endpoint != (max(ref[:2]), max(ref[2:4]), *ref[4:]):
                raise ValueError("Independent score mismatch")
        margins.append((y[4][0] - y[4][1]) - (y[0][0] - y[0][1]))
    return margins


def checked(size, part, file=None):
    path = marker(size, part)
    doc = j.c.load(file or path, config(size, part))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 5400:
        raise ValueError("Changed measurement")
    if part == SWAP:
        return donors(raw.read_bytes(), checked(size, TRAIN))
    data = scores(raw.read_bytes(), len(p.samples(part)), part == TRAIN)
    if part == TEST and size == WIDE:
        first = [int(data[i][4]) for i in range(5 * p.COUNT) if i // 5 % 4 < 3]
        if first != p.c.winners()[: 5 * p.c.ROWS]:
            raise ValueError("Held outcomes changed")
    return data


def measure(path, ref, seq, exe, flag):
    width, info, files = ref
    path.parent.mkdir(parents=True, exist_ok=True)
    verify = f.d.tr.r.t.a.verify
    verify(info, files)
    sample = seq + [seq[i] for i in duplicates(len(seq))]
    raw, sec = f.v.c.base.native.execute(
        width, files, sample, exe, path, extra=(str(flag),)
    )
    verify(info, files)
    doc = {"sha": checksum(raw), "seconds": sec}
    raw.replace(path.with_suffix(".bin"))
    return doc


def run(size, part):
    path = marker(size, part)
    if path.is_file():
        return checked(size, part)
    cfg = config(size, part)
    if part == SWAP:
        doc = measure(path, base(size), pairs(), earlier.native.EXE, 24)
    else:
        doc = measure(path, base(size), p.samples(part), native.EXE, int(part == TRAIN))
    j.c.save(path, cfg, doc, lambda file: checked(size, part, file))
    print("Verified", size, part, round(doc["seconds"], 1), flush=True)


def jobs():
    from campaign import Work

    yield p.job()
    yield native.job()
    for size in SIZES:
        deps = [
            p.TOK,
            native.BUILD,
            earlier.native.BUILD,
            f.old.READY,
            p.command.p.READY,
            previous.d.tr.stage().marker(SMALL),
            p.c.READY,
        ]
        for part in (TRAIN, SWAP, TEST):
            path = marker(size, part)
            yield Work(
                "lookup-trace-" + size + "-" + part,
                path,
                (*j.c.d.job().command[:-2], SCRIPT.name, size, part),
                tuple(deps),
            )
            deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
