"""Paired routing and local-to-final causal measurements at the two deployed widths."""

import math
import struct
import sys
from pathlib import Path

import dense_context_cross as x
import dense_route_prepare as p
from binding_portable import checksum
from skills_probe import digest
from width_study import read

u = p.site
a = u.a
ROOT = p.ROOT
SCRIPT = Path(__file__)
ARCHIVE, OTHER = PANELS = ("archive", "matched")
JOINT, SEARCH, REST, LAST, ALL, FIT, CENTER, SHUFFLE, BACK = ARMS = (
    "joint",
    "donor",
    "later",
    "last",
    "all",
    *a.EDITS,
    "reset",
)
DIMS = {a.WIDE: 3072, a.NARROW: 2816}
END = [35, 6566, 1058]
PRE = struct.Struct("<8d")
POST = struct.Struct("<4di")
STRIDE = len(ARMS) * (PRE.size + POST.size)


def marker(w, group):
    if w not in DIMS or group not in PANELS:
        raise ValueError("Unknown deployment or panel")
    return ROOT / (w + "-" + group + ".json")


def paired(tokens):
    if tokens[-4:] == [34, *END]:
        tokens = tokens[:-3]
    if not tokens or tokens[-1] != 34:
        raise ValueError("Missing work boundary")
    return tokens, tokens + END


def indices():
    for i in range(0, x.LOGIC, 32):
        yield from range(i, i + 8)
    for name in range(x.CARDS // 24):
        for turn in (name % 4, name % 4 + 4):
            offset = x.LOGIC + name * 24 + turn * 3
            yield from range(offset, offset + 3)


def inputs(group):
    prompts = []
    labels = []
    if group == ARCHIVE:
        ids = u.c.d.inputs()
        positions = u.cap.wide.positions(list(map(len, ids)))
        for j in range(512, 768):
            name = ("work", "partial", "complete", "tool")[(j - 512) // 64]
            prompts.append(ids[j])
            labels.append((name, j % 64, "direct" if name == "tool" else "open", -1))
        for j in (*range(512, 576), *range(704, 768)):
            work = j < 576
            prompts.append(paired(ids[j])[int(work)])
            labels.append(
                ("work" if work else "tool", j % 64, "direct" if work else "open", -1)
            )
        samples = positions[512:] + u.cap.wide.positions(list(map(len, prompts[256:])))
    elif group == OTHER:
        original = x.checked()
        known = x.cases()
        labels_to_ids = dict(zip(x.LETTERS, x.CODES, strict=True)) | x.gain.tab.ACTIONS
        for j in indices():
            name = "logic" if j < x.LOGIC else "cards"
            gold = labels_to_ids[known[j][0]["gold"]]
            for mode, prompt in zip(
                ("open", "direct"), paired(original[j]), strict=True
            ):
                prompts.append(prompt)
                labels.append((name, j, mode, gold))
        samples = u.cap.wide.positions(list(map(len, prompts)))
    else:
        raise ValueError("Unknown cohort")
    if len(prompts) != (384 if group == ARCHIVE else 480) or len(
        set(map(tuple, prompts))
    ) != len(prompts):
        raise ValueError("Incomplete contrast")
    entries = []
    for v, idx, meta in zip(prompts, samples, labels, strict=True):
        if (
            v[0] != 1
            or len(idx) != 5
            or idx[0] != 0
            or max(idx) >= len(v) - 1
            or sorted(set(idx)) != idx
            or meta[2] == "direct"
            and v[-4:] != [34, *END]
        ):
            raise ValueError("Misaligned positions")
        entries.append([*v, *idx[1:]])
    return entries, labels


def config(w, group):
    marker(w, group)
    entries, labels = inputs(group)
    return {
        "driver": checksum(SCRIPT),
        "code": p.recipe(),
        "build": p.built(),
        "donors": p.checked(),
        "frozen": u.config(),
        "switch": read(u.DONE)["digest"],
        "records": digest((entries, labels)),
        "width": w,
        "group": group,
        "arms": list(ARMS),
        "panel": x.config() if group == OTHER else u.c.d.PIN,
    }


def unpack(block):
    if len(block) != STRIDE:
        raise ValueError("Truncated measurement")
    readings = {}
    for i, name in enumerate(ARMS):
        left = PRE.unpack_from(block, i * PRE.size)
        right = POST.unpack_from(block, len(ARMS) * PRE.size + i * POST.size)
        row = [*left, *right]
        if not (
            0 <= row[-1] < 131072 and all(math.isfinite(v) and v >= 0 for v in row[:-1])
        ):
            raise ValueError("Bad measurements")
        readings[name] = row
    start, donor, rest, last, all_, _fit, _center, _shuffle, back = readings.values()
    if (
        start != back
        or donor != all_
        or any(start[:4])
        or any(start[8:10])
        or any(donor[4:8])
        or start[4:8] != donor[:4]
        or any(rest[5:8])
        or any(rest[10:12])
        or rest[0] != 0
        or last[0] != 0
        or last[5] != 0
        or rest[1:4] != donor[1:4]
        or last[1] != donor[1]
        or start[10:12] != rest[8:10]
    ):
        raise ValueError("Intervention or replay changed")
    return readings


def repeats(size):
    return tuple(range(0, size, 48))


def decode(path, n):
    replay = repeats(n)
    if path.stat().st_size != (n + len(replay)) * STRIDE:
        raise ValueError("Incomplete recording")
    with path.open("rb") as f:
        data = [unpack(f.read(STRIDE)) for _ in range(n)]
        if any(data[j] != unpack(f.read(STRIDE)) for j in replay):
            raise ValueError("Changed repeat")
    return data


def checked(w, group, file=None):
    dest = marker(w, group)
    doc = p.c.load(file or dest, config(w, group))
    path = dest.with_suffix(".bin")
    entries, meta = inputs(group)
    if not 0 < doc["seconds"] < 86400 or checksum(path) != doc["sha256"]:
        raise ValueError("Altered native measurements")
    return meta, decode(path, len(entries)), doc["seconds"]


def paths(w):
    deployment = u.c.load(u.DONE, u.config())
    for label in (u.RESTORE, *u.EDITS):
        if checksum(u.files(w, label)[1]) != deployment[u.key(w, label)]["adapter"]:
            raise ValueError("Changed adapter")
    base, adapter = u.files(w, u.RESTORE)
    if checksum(base) != deployment[u.key(w, u.RESTORE)]["model"]:
        raise ValueError("Changed model")
    return (base, adapter), (p.donor(w), *(u.files(w, label)[1] for label in u.EDITS))


def run(w, group):
    dest = marker(w, group)
    if dest.exists():
        return checked(w, group)
    cfg = config(w, group)
    entries, _ = inputs(group)
    files, extra = paths(w)

    def execute(data, sink):
        n = len(data)
        tmp, dt = p.runner.execute(
            w,
            files,
            data + [data[i] for i in repeats(n)],
            p.EXE,
            sink,
            head=f"{DIMS[w]} ",
            extra=extra,
        )
        return tmp, decode(tmp, n), dt

    indexes = list(repeats(len(entries)))
    sample, expected, _ = execute(
        [entries[j] for j in indexes], dest.with_name(w + "-" + group + "-smoke.json")
    )
    sample.unlink()
    print("Verified pilot", w, group, len(indexes), flush=True)
    tmp, values, elapsed = execute(entries, dest)
    if [values[i] for i in indexes] != expected:
        raise ValueError("Pilot changed")
    paths(w)
    final = dest.with_suffix(".bin")
    tmp.replace(final)
    p.c.save(
        dest,
        cfg,
        {"seconds": elapsed, "sha256": checksum(final)},
        lambda t: checked(w, group, t),
    )
    print("Verified routing", w, group, len(entries), round(elapsed, 2), flush=True)


def jobs():
    from campaign import Work

    yield from p.jobs()
    for group in PANELS:
        for w in (a.NARROW, a.WIDE):
            need = [p.FILES, p.BUILD, u.DONE]
            if group == OTHER:
                need.extend([x.READY, marker(w, ARCHIVE)])
            yield Work(
                "route-boundary-" + w + "-" + group,
                marker(w, group),
                (*u.c.d.job().command[:-2], SCRIPT.name, w, group),
                tuple(need),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
