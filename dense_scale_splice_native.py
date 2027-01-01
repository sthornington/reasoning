"""Replay reciprocal weight exchanges and verify the donor and recipient boundaries."""

import os
import subprocess
import sys
from pathlib import Path
from time import monotonic

import dense_scale_splice_inputs as panel
from binding_portable import checksum
from width_study import read

d, j = panel.d, panel.j
old = d.prior.native
SCRIPT = Path(__file__)
ROOT = panel.ROOT
ORDER = (
    "padded",
    *(
        label + str(n)
        for n in d.s.CUTS
        for label in ("joint", "carry", "restore", "inject")
    ),
    "reopen",
)
z = j.d.previous.isolate(panel.z)
z.N = 192
z.DUP = (*panel.z.DUP, *(96 + i for i in panel.z.DUP))
z.samples = lambda split: panel.frozen()["entries"]
UNIT = z.STEPS * z.WIDTH * 4


def marker(m):
    if m not in ORDER:
        raise ValueError("Unknown capture")
    return ROOT / (m + ".json")


def deployment(m):
    return old.deployment(m) if m in ("padded", "reopen") else d.deployment(m)


def config(m):
    return {
        "driver": checksum(SCRIPT),
        "runner": old.built(),
        "tag": m,
        "refs": [read(v)["digest"] for v in (d.READY, panel.READY, d.prior.READY)],
        "model": deployment(m)[1],
    }


def compact(blob, positions):
    # Native records hold six samples before each FFN, then every token at the boundary.
    cell = z.WIDTH * 4
    start = len(z.f.LAYERS) * UNIT
    end = len(blob) - z.c.trace.REC.size
    if len(positions) != z.STEPS or any(
        i < 0 or start + cell * (i + 1) > end for i in positions
    ):
        raise ValueError("Invalid tail locations")
    return blob[: 2 * UNIT] + b"".join(
        blob[start + cell * i : start + cell * (i + 1)] for i in positions
    )


def extract(m, tmp, dest):
    previous = old.marker(m).with_suffix(".bin") if m in old.ORDER else None
    if previous is not None:
        old.checked(m, verify=True)
    with tmp.open("rb") as h, dest.open("wb") as out:
        for i, ((seq, ix), (pos, size)) in enumerate(
            zip(z.samples(z.HELD), z.blocks(z.HELD), strict=False)
        ):
            if size != z.stride(len(seq)) or h.tell() != pos:
                raise ValueError("Capture offsets changed")
            blob = h.read(size)
            if len(blob) != size:
                raise ValueError("Truncated capture")
            if previous is not None and i < panel.z.N:
                with previous.open("rb") as p:
                    p.seek(pos)
                    if blob != p.read(size):
                        raise ValueError("Different archived control")
            out.write(compact(blob, ix))


def compare(a, b, index):
    with a.open("rb") as f, b.open("rb") as g:
        for k in range(z.N):
            start = (3 * k + index) * UNIT
            f.seek(start)
            g.seek(start)
            row = f.read(UNIT)
            if len(row) != UNIT or row != g.read(UNIT):
                raise ValueError(
                    "Unexpected divergence at feed-forward input " + str(index)
                )


def checked(m, file=None, verify=False):
    path = marker(m)
    doc = j.c.load(file or path, config(m))
    raw = path.with_suffix(".bin")
    if (
        len(doc["rows"]) != z.N
        or raw.stat().st_size != 3 * z.N * UNIT
        or not 0 < doc["seconds"] < 7200
    ):
        raise ValueError("Incomplete replay")
    if m == "reopen":
        parent = checked("padded")
        if any(doc[key] != parent[key] for key in ("raw", "sha", "rows")):
            raise ValueError("Failed to restore parent")
    if verify:
        if doc["sha"] != checksum(raw):
            raise ValueError("Changed replay")
        compare(raw, marker("padded").with_suffix(".bin"), 0)
        if m in d.SOURCES:
            donor = d.SOURCES[m][0]
            compare(raw, marker(donor).with_suffix(".bin"), 1)
    return doc


def run(m):
    target = marker(m)
    if target.exists():
        return checked(m, verify=True)
    cfg = config(m)
    _, ref, paths = deployment(m)
    z.r.t.a.verify(ref, paths)
    items = z.inputs(z.HELD)
    payload = [
        str(len(items)),
        *[" ".join(map(str, [len(x), *x, *ix])) for x, ix in items],
    ]
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(z.RUNTIME)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    tmp = target.with_suffix(".partial")
    log = target.with_suffix(".log")
    start = monotonic()
    with log.open("wb") as h:
        subprocess.run(
            [old.EXE, *paths, tmp, "4"],
            input="\n".join(payload) + "\n",
            text=True,
            stderr=h,
            env=env,
            check=True,
        )
    sec = monotonic() - start
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Incomplete GPU load")
    rows = z.validate(tmp, z.HELD)
    compacted = target.with_suffix(".staging")
    extract(m, tmp, compacted)
    z.r.t.a.verify(ref, paths)
    data = {
        "sha": checksum(compacted),
        "raw": checksum(tmp),
        "seconds": sec,
        "rows": rows,
    }
    compacted.replace(target.with_suffix(".bin"))
    j.c.save(target, cfg, data, lambda file: checked(m, file, True))
    tmp.unlink()
    print("Verified reciprocal replay", m, len(items), round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    yield d.job()
    yield panel.job()
    deps = [d.READY, panel.READY, old.BUILD, d.prior.READY]
    for m in ORDER:
        yield Work(
            "splice-record-" + m,
            marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(marker(m))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
