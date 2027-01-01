"""Observe block 12 on training answer prefixes before each identifier is complete."""

from functools import cache
from pathlib import Path

import dense_three_key_fit as key
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = key.ROOT / "prefix"
READY = ROOT / "contexts.json"
BINARY = READY.with_suffix(".bin")
trace = key.trace
PREFIX = 4
SIZE = PREFIX * key.donor.W * 2


@cache
def inputs():
    rows = trace.source.data.checked()["rows"][: trace.source.data.TRAIN]
    seq = trace.inputs()
    for i, (p, (q, y)) in enumerate(zip(seq, rows, strict=True)):
        where = trace.source.data.positions(p)[i % 3]
        if p != q or y[1] != 1032 or y[2:5] != [q[k] for k in where]:
            raise ValueError("Unexpected training prefix")
    return [q + y[:PREFIX] for q, y in rows]


def config():
    return {
        "driver": checksum(SCRIPT),
        "parent": read(key.READY)["digest"],
        "trace": trace.stage().config(),
        "length": PREFIX,
        "inputs": digest(inputs()),
    }


def extract(path, seq, repeats, stage):
    full = seq + [seq[i] for i in repeats]
    spans = stage.spans(full)
    if (
        stage.LAYERS != (12,)
        or path.stat().st_size != sum(spans[-1]) + stage.b.STATS.size
    ):
        raise ValueError("Incorrect trace size or depth")
    rows = []
    with path.open("rb") as f:
        for start, size in spans:
            if size <= SIZE:
                raise ValueError("Too few positions")
            f.seek(start + size - SIZE)
            rows.append(f.read(SIZE))
    if rows[len(seq) :] != [rows[i] for i in repeats]:
        raise ValueError("Unstable prefix activations")
    return b"".join(rows[: len(seq)])


def checked(file=READY):
    doc = key.t.j.c.load(file, config())
    if (
        BINARY.stat().st_size != len(inputs()) * SIZE
        or doc["sha"] != checksum(BINARY)
        or not 0 < doc["seconds"] < 7200
    ):
        raise ValueError("Corrupt prefix capture")
    return BINARY


def run():
    if READY.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    stage = trace.stage()
    cfg = config()
    n, ref, files, v = stage.word.deployment(stage.word.PLUS)
    verify = stage.t.c.tr.r.t.a.verify
    seq = inputs()
    verify(ref, files)
    tmp, sec = stage.t.execute(
        n,
        files,
        seq + [seq[i] for i in stage.REPEATS],
        stage.EXE,
        READY,
        stage.b.vector(v),
    )
    verify(ref, files)
    BINARY.write_bytes(extract(tmp, seq, stage.REPEATS, stage))
    key.t.j.c.save(READY, cfg, {"sha": checksum(BINARY), "seconds": sec}, checked)
    tmp.unlink()
    print("Verified training prefixes", len(seq), round(sec, 2), flush=True)


def job():
    from campaign import Work

    return Work(
        "prefix-trace",
        READY,
        (*key.t.j.c.d.job().command[:-2], SCRIPT.name),
        (trace.BUILD, key.READY, trace.READY, trace.source.data.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
