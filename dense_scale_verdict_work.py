"""Generate training work with the unedited 2.63B file before any teacher fitting."""

from functools import cache
from pathlib import Path

import dense_scale_work_suffix as suffix
from binding_portable import checksum
from skills_probe import digest
from width_study import read

w = suffix.w
d, c, j = w.d, w.c, w.j
SCRIPT = Path(__file__)
ROOT = d.ROOT / "verdict"
TRAIN = "train"
READY = ROOT / "write-zero.json"
KINDS = ("load", "total")


@cache
def training():
    qs = d.tr.questions(TRAIN)
    ids = d.tr.inputs()[TRAIN]
    if len(qs) != 288 or len(ids) != len(qs) or len({q.uid for q in qs}) != len(qs):
        raise ValueError("Training draw changed")
    if any(x[-4:] != [34, *w.reserve.END] for x in ids):
        raise ValueError("Changed work prompt")
    if set(map(tuple, ids)) & set(map(tuple, w.joined()[1])):
        raise ValueError("Overlapping questions")
    return qs, ids


writer = j.d.previous.isolate(w)
writer.ROOT = ROOT
writer.SCRIPT = SCRIPT
writer.joined = training
original = writer.config


def config(task, m):
    if (task, m) != (w.WRITE, w.ZERO):
        raise ValueError("Expected training work")
    return {
        **original(task, m),
        "author": checksum(w.SCRIPT),
        "parent": read(d.READY)["digest"],
    }


writer.config = config


@cache
def checked():
    return writer.checked(w.WRITE, w.ZERO)


def eligible(q, path, ids, kinds):
    if q.kind not in kinds:
        return None
    match = suffix.locate(q.code, path)
    if match is None:
        return None
    index, label, _, alt = match
    pairs = suffix.CODES["word" if q.code == "word" else "ab"][1]
    slot = next(i for i, pair in enumerate(pairs) if alt in pair)
    axis = (2 if q.code == "word" else 0) + slot
    tokens = ids[:-3] + path[:index]
    if not 4 < len(tokens) <= 512 or 35 in path or 2 in path:
        raise ValueError("Invalid work prefix")
    return tokens, axis, label


def subset(qs, ids, paths, kinds):
    result = []
    for i, (q, x, p) in enumerate(zip(qs, ids, paths, strict=True)):
        item = eligible(q, p, x, kinds)
        if item is not None:
            result.append((i, *item))
    if not result or len({tuple(r[1]) for r in result}) != len(result):
        raise ValueError("Missing or repeated prefixes")
    return result


@cache
def sample(part):
    if part == TRAIN:
        return subset(*training(), checked()["work"], KINDS)
    if part == "test":
        return subset(*w.joined(), w.checked(w.WRITE, w.ZERO)["work"], w.KINDS)
    raise ValueError("Unknown panel")


def job():
    from campaign import Work

    return Work(
        "verdict-write-zero",
        READY,
        (*j.c.d.job().command[:-2], SCRIPT.name),
        (d.READY, w.marker(w.READ, c.RESET)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        writer.run(w.WRITE, w.ZERO)
        print("Training work verified", digest(checked()["inputs"])[:8], flush=True)
