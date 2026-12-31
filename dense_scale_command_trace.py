"""Capture paired uncut and cut states on exactly the same full-command prefixes."""

import sys
from functools import cache
from pathlib import Path

import dense_scale_command_prefixes as p
from binding_portable import checksum
from skills_probe import digest
from width_study import read

x = p.x
j, c = x.j, x.c
ROOT = p.ROOT / "trace"
SCRIPT = Path(__file__)
N = 1260
TRAIN = 840
DUP = tuple(range(0, N, 60))
ORDER = x.ORDER
SECTIONS = ("opening", "verb", "argument", "end")


def offsets(commands):
    rows = []
    for cmd in commands:
        ids = cmd["ids"]
        tag = cmd["kind"]
        for i, y in enumerate(ids):
            part = (
                "opening"
                if not i
                else "end"
                if i == len(ids) - 1
                else "verb"
                if i < len(p.s.WORDS[tag])
                else "argument"
            )
            rows.append((cmd["name"], cmd["form"], tag, i, part, y, cmd["index"]))
    return rows


def partners(data):
    by = {(name, form, tag, i): k for k, (name, form, tag, i, *_) in enumerate(data)}
    if len(by) != len(data):
        raise ValueError("Duplicate position")
    out = []
    for name, form, tag, i, part, *_ in data:
        pair = by.get((name ^ 1, form, tag, i))
        if pair is None or data[pair][4] != part or name >= 12:
            raise ValueError("Wrong training exchange")
        out.append(pair)
    if not all(out[v] == k and k != v for k, v in enumerate(out)):
        raise ValueError("Broken exchange")
    return out


@cache
def manifest():
    cmds = p.checked()
    data = offsets(cmds)
    if len(data) != N or any((i < TRAIN) != (r[0] < 12) for i, r in enumerate(data)):
        raise ValueError("Changed token counts")
    partners(data[:TRAIN])
    seq = p.s.checked()
    samples = [
        seq[q["index"]][0] + q["ids"][:k] for q in cmds for k in range(len(q["ids"]))
    ]
    if len(set(map(tuple, samples))) != N:
        raise ValueError("Repeated history")
    return data, samples


def marker(m):
    if m not in ORDER:
        raise ValueError("Bad command source")
    return ROOT / (m + ".json")


def config(m):
    return {
        "script": checksum(SCRIPT),
        "native": x.built(),
        "deployment": x.deployment(m)[1],
        "command": read(p.READY)["digest"],
        "reference": read(x.marker(m))["digest"],
        "sample": digest(manifest()),
        "mode": m,
    }


def verify(m, path):
    width = x.stride(m)
    if path.stat().st_size != (N + len(DUP)) * width:
        raise ValueError("Broken command trace")
    terms = manifest()[0]
    prior = {idx: x.r.N + k for k, idx in enumerate(x.HISTORY)}
    preds = []
    with path.open("rb") as h, x.marker(m).with_suffix(".bin").open("rb") as old:
        for k, entry in enumerate(terms):
            if k < TRAIN and entry[3] == 0:
                old.seek(prior[entry[6]] * width)
                h.seek(k * width)
                if old.read(width) != h.read(width):
                    raise ValueError("Opening disagrees with original capture")
            h.seek((k + 1) * width - c.trace.REC.size)
            preds.append(c.trace.winner(c.trace.REC.unpack(h.read(c.trace.REC.size))))
        for i, k in enumerate(DUP, N):
            h.seek(k * width)
            v = h.read(width)
            h.seek(i * width)
            if v != h.read(width):
                raise ValueError("Duplicate changed")
    return preds


def checked(m, file=None, verify_file=False):
    doc = j.c.load(file or marker(m), config(m))
    path = marker(m).with_suffix(".bin")
    if (
        len(doc["pred"]) != N
        or any(v not in range(131072) for v in doc["pred"])
        or not 0 < doc["seconds"] < 900
        or (m == x.BACK and doc["sha"] != checked(x.FIT)["sha"])
    ):
        raise ValueError("Bad command results or rollback")
    if verify_file and (checksum(path) != doc["sha"] or verify(m, path) != doc["pred"]):
        raise ValueError("Changed activation capture")
    return doc


def run(m):
    dest = marker(m)
    if dest.exists():
        return checked(m, verify_file=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(m)
    seq = manifest()[1]
    w, ref, paths = x.deployment(m)
    x.r.t.a.verify(ref, paths)
    tmp, sec = c.base.native.execute(
        w, paths, seq + [seq[k] for k in DUP], x.exe(m), dest
    )
    preds = verify(m, tmp)
    x.r.t.a.verify(ref, paths)
    data = {"pred": preds, "sha": checksum(tmp), "seconds": sec}
    tmp.replace(dest.with_suffix(".bin"))
    j.c.save(dest, cfg, data, lambda f: checked(m, f, True))
    print("Verified complete-command states", m, len(preds), round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    yield p.job()
    deps = [p.READY, x.BUILD, x.marker(x.BACK)]
    for m in ORDER:
        yield Work(
            "command-states-" + m,
            marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(marker(m))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
