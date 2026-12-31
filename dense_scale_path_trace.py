"""Compare two premises under identical short work histories, keeping only layer 22."""

import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_scale_entry_next as n
from binding_portable import checksum
from skills_probe import digest
from width_study import read

e, j, v = n.e, n.j, n.v
x, s, c = e.x, e.s, e.c
ROOT = n.t.ROOT / "path"
SCRIPT = Path(__file__)
READY = ROOT / "states.json"
LENGTHS = (0, 1, 2, 4, 8)
DUP = (0, 1, -2, -1)


@cache
def panel():
    qs = s.study()[s.TRAIN]
    tokens = x.r.origin.inputs()[s.TRAIN]
    verified = n.t.d.p.f.teacher.checked(s.TRAIN)["rows"]
    if any(
        q.uid != r[0] or q.answer != r[1] or not r[3]
        for q, r in zip(qs, verified, strict=True)
    ):
        raise ValueError("Unverified calibration answers")
    fit, _ = e.split(qs, tokens, True)
    use = {q.group for q, _ in fit}
    pairs = x.f.pairs.partners(qs)
    ordered = sorted(
        (i for i, q in enumerate(qs) if q.side == 0),
        key=lambda i: (
            qs[i].group not in use,
            qs[i].kind,
            qs[i].group,
            qs[i].code,
            qs[i].direction,
        ),
    )
    if (
        len(fit) != e.N
        or len(qs) != 2 * e.N
        or len(ordered) != e.N
        or any((qs[i].group in use) != (k < e.N // 2) for k, i in enumerate(ordered))
        or any(z[-4:] != [34, 35, 6566, 1058] for z in tokens)
    ):
        raise ValueError("Different training split")
    return [(tokens[i][:-3], tokens[pairs[i]][:-3]) for i in ordered]


def config():
    return {
        "script": checksum(SCRIPT),
        "generator": checksum(n.SCRIPT),
        "split": checksum(e.SCRIPT),
        "native": x.built(),
        "prompts": digest(panel()),
        "teacher": read(n.t.d.p.f.teacher.marker(s.TRAIN))["digest"],
        "policy": n.t.student().setup(n.c.BASE, n.t.LONG)[0],
        "source": {m: x.deployment(m)[1] for m in (x.PARENT, x.FIT)},
        "prior": read(n.READY)["digest"],
    }


def requests(pairs, paths):
    seq, sizes = [], []
    for pair, work in zip(pairs, paths, strict=True):
        k = next((i for i, z in enumerate(work) if z in (2, 35)), len(work))
        sizes.append(k)
        for depth in LENGTHS:
            if depth <= k:
                seq.extend(p + list(work[:depth]) for p in pair)
    if (
        any(not 4 < len(row) <= 512 for row in seq)
        or len(set(map(tuple, seq))) != len(seq)
        or len(seq) + len(DUP) > 1536
    ):
        raise ValueError("Invalid common histories")
    return seq, sizes


def histories():
    _, ref, paths = x.deployment(x.PARENT)
    model, adapter = paths
    x.r.t.a.verify(ref, paths)
    with v.e.server(
        model,
        str(v.t.t.search.c.m.runtime.SERVER),
        slots=v.SLOTS,
        log=subprocess.DEVNULL,
        context_per_slot=v.e.pr.CONTEXT,
        adapter=adapter,
    ) as client:
        v.e.pr.check_template(client)
        v.t.t.search.criterion.verify_adapter(client, adapter)
        engine = v.e.pr.Portable(client, v.SLOTS, "deliberating")
        ids = [pair[(i + i // 2) % 2] for i, pair in enumerate(panel())]
        work = n.complete(engine, ids, LENGTHS[-1])
        if work != n.complete(engine, ids, LENGTHS[-1]):
            raise ValueError("Nonrepeatable donor")
        v.t.t.search.criterion.verify_adapter(client, adapter)
    x.r.t.a.verify(ref, paths)
    return requests(panel(), work)


def terms(sizes):
    if len(sizes) != e.N or any(
        type(k) != int or not 0 <= k <= LENGTHS[-1] for k in sizes
    ):
        raise ValueError("Invalid counts")
    ids = [
        (i, d, side)
        for i, size in enumerate(sizes)
        for d in LENGTHS
        if d <= size
        for side in (0, 1)
    ]
    for first in (True, False):
        if {d for i, d, _ in ids if (i < e.N // 2) == first} != set(LENGTHS):
            raise ValueError("Missing prefix lengths")
    return ids


def dest(m):
    return ROOT / (m + ".bin")


def strip(m, path, count, target):
    block = x.stride(m)
    if path.stat().st_size != (count + len(DUP)) * block:
        raise ValueError("Partial path capture")
    with path.open("rb") as raw, target.open("wb") as out:
        for _ in range(count):
            data = raw.read(block)
            # Discard every output statistic and the three earlier positions.
            out.write(data[12 * x.width(m) : -c.trace.REC.size])
        for i, k in enumerate(DUP, count):
            raw.seek(i * block)
            repeated = raw.read(block)
            raw.seek((k % count) * block)
            if repeated != raw.read(block):
                raise ValueError("Duplicate state changed")


def checked(file=READY, verify=False):
    data = j.c.load(file, config())
    count = len(terms(data["sizes"]))
    if data["sha"][x.BACK] != data["sha"][x.FIT] or set(data["sha"]) != set(x.ORDER):
        raise ValueError("Changed rollback")
    for m in x.ORDER:
        path = dest(x.FIT if m == x.BACK else m)
        if (
            not 0 < data["seconds"][m] < 1800
            or path.stat().st_size != 4 * count * (x.width(m) + x.f.W)
            or (verify and checksum(path) != data["sha"][m])
        ):
            raise ValueError("Invalid saved states")
    return data


def run():
    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    seq, sizes = histories()
    if len(terms(sizes)) != len(seq):
        raise ValueError("Unpaired states")
    sha, seconds = {}, {}
    with TemporaryDirectory(dir="/dev/shm") as tmp:
        for m in x.ORDER:
            w, ref, paths = x.deployment(m)
            x.r.t.a.verify(ref, paths)
            raw, sec = c.base.native.execute(
                w, paths, seq + [seq[k] for k in DUP], x.exe(m), Path(tmp) / m
            )
            out = dest(m) if m != x.BACK else Path(tmp) / "check.bin"
            strip(m, raw, len(seq), out)
            raw.unlink()
            sha[m], seconds[m] = checksum(out), sec
            x.r.t.a.verify(ref, paths)
            print("Verified paired states", m, len(seq), round(sec, 2), flush=True)
    j.c.save(
        READY,
        cfg,
        {"sha": sha, "seconds": seconds, "sizes": sizes},
        lambda p: checked(p, True),
    )


def job():
    from campaign import Work

    return Work(
        "path-trace",
        READY,
        (*j.c.d.job().command[:-2], SCRIPT.name),
        (n.READY, x.BUILD, e.marker(e.BACK)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
