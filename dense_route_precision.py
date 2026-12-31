"""Trace the same interventions on the same decoded weights in a different format."""

import sys
from pathlib import Path

import dense_route_expand as e
from binding_portable import checksum

t, v, p = e.t, e.v, e.p
SCRIPT = Path(__file__)
GROUP = v.OTHER


def marker(w):
    return e.ROOT / t.marker(w, GROUP).name


def config(w):
    return {
        "driver": checksum(SCRIPT),
        "file": e.checked(w),
        "reference": checksum(t.marker(w, GROUP)),
        "native": t.config(w, GROUP),
    }


def header(block, prior):
    if len(block) != t.STRIDE:
        raise ValueError("Incomplete trace")
    saved = [t.NAMES.index(a) for a in v.ARMS]

    def pick(offset, size):
        return b"".join(
            block[offset + size * k : offset + size * (k + 1)] for k in saved
        )

    initial = pick(0, v.PRE.size)
    final = pick(v.PRE.size * len(t.NAMES), v.POST.size)
    new = v.unpack(initial + final)
    if any(new[k][:8] != prior[k][:8] for k in v.ARMS):
        raise ValueError("Effect before first reformatted layer")
    return new


def decode(path, prior, original):
    with path.open("rb") as f:
        refs = [header(f.read(t.STRIDE), row) for row in prior]
    rows = t.decode(path, refs)
    if any(a[0][0] != b[0][0] for a, b in zip(rows, original, strict=True)):
        raise ValueError("Mismatched intervention before first expanded layer")
    return rows


def references(w):
    meta, prior, _ = v.checked(w, GROUP)
    file = t.marker(w, GROUP)
    saved = p.c.load(file, t.config(w, GROUP))
    original = file.with_suffix(".bin")
    if checksum(original) != saved["sha256"]:
        raise ValueError("Changed path reference")
    return meta, prior, t.decode(original, prior)


def checked(w, file=None):
    dest = marker(w)
    doc = p.c.load(file or dest, config(w))
    path = dest.with_suffix(".bin")
    if not 0 < doc["seconds"] < 86400 or checksum(path) != doc["sha256"]:
        raise ValueError("Changed precision trace")
    meta, prior, original = references(w)
    return meta, original, decode(path, prior, original), doc["seconds"]


def run(w):
    dest = marker(w)
    if dest.exists():
        return checked(w)
    cfg = config(w)
    _, prior, original = references(w)
    e.checked(w, verify=True)
    (_, adapter), extra = v.paths(w)
    entries, _ = v.inputs(GROUP)

    def measure(ids, sink):
        batch = [entries[i] for i in ids]
        tmp, sec = p.runner.execute(
            w,
            (e.marker(w).with_suffix(".gguf"), adapter),
            batch + [batch[i] for i in v.repeats(len(batch))],
            t.EXE,
            sink,
            head=f"{v.DIMS[w]} ",
            extra=extra,
        )
        values = decode(tmp, [prior[i] for i in ids], [original[i] for i in ids])
        return tmp, values, sec

    selection = v.repeats(len(entries))
    trial, ref, _ = measure(selection, dest.with_suffix(".pilot.json"))
    trial.unlink()
    print("Verified layer 2 unchanged on pilot", w, len(selection), flush=True)
    raw, data, sec = measure(range(len(entries)), dest)
    if [data[i] for i in selection] != ref:
        raise ValueError("Changed precision pilot")
    v.paths(w)
    e.checked(w, verify=True)
    out = dest.with_suffix(".bin")
    raw.replace(out)
    p.c.save(
        dest, cfg, {"sha256": checksum(out), "seconds": sec}, lambda f: checked(w, f)
    )
    print("Verified precision", w, len(data), round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    for w in (v.a.NARROW, v.a.WIDE):
        yield e.job(w)
        yield Work(
            "route-precision-" + w,
            marker(w),
            (*v.u.c.d.job().command[:-2], SCRIPT.name, w),
            (t.BUILD, p.FILES, t.marker(w, GROUP), e.marker(w)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
