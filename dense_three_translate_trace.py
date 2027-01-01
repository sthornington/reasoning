"""Pair final feed-forward states from intact and compact independent runs."""

import sys
from functools import cache
from pathlib import Path

import dense_three_drift_gate as gate
import dense_three_span_transfer as transfer
from binding_portable import checksum
from skills_probe import digest
from width_study import read

x, t, e = gate.x, gate.t, gate.e
ROOT = gate.f.ROOT / "translate"
SCRIPT = Path(__file__)
BASE, CUT = MODELS = gate.ARMS
N = 5208
D = 8448
STRIDE = 4 * (D + 3)
PART = N // 3
REPEATS = tuple(range(0, PART, 39))
SPLITS = (1128, 1632, 384, 2064)


@cache
def inputs():
    tr = t.f.gate.tr
    terms, _ = tr.commands.manifest()
    group = [i // 32 for i in range(768)] + [r[0] for r in terms if r[3]]
    commands = [s for i, s in zip(group, tr.inputs(), strict=True) if i < 12]
    parts = commands, gate.f.g.tr.inputs()[:1632], e.g.inputs(), e.capture.inputs()
    seq = [a for part in parts for a in part]
    seen = set(map(tuple, seq))
    if (
        tuple(map(len, parts)) != SPLITS
        or len(seen) != N
        or min(map(len, seq)) <= 4
        or max(map(len, seq)) >= 488
        or seen & set(map(tuple, x.inputs() + transfer.inputs()))
        or PART + len(REPEATS) > 2200
    ):
        raise ValueError("Non-independent pairing or unexpected lengths")
    return seq


def marker(model):
    if model not in MODELS:
        raise ValueError("Unknown capture")
    return ROOT / (model + ".json")


def config(model):
    _, ref, _, v = gate.deployment(model)
    return {
        "driver": checksum(SCRIPT),
        "model": ref,
        "vector": t.b.checked_files()["vectors"][v],
        "native": e.g.d.built(),
        "input": digest(inputs()),
        "groups": list(SPLITS),
        "prior": read(gate.marker(model))["digest"],
    }


def validate(path):
    if path.stat().st_size != (PART + len(REPEATS)) * STRIDE + t.b.STATS.size:
        raise ValueError("Wrong feature record size")
    with path.open("rb") as h:
        for j, i in enumerate(REPEATS, PART):
            h.seek(i * STRIDE)
            row = h.read(STRIDE)
            h.seek(j * STRIDE)
            if h.read(STRIDE) != row:
                raise ValueError("Changed feature repeat")
        h.seek(-t.b.STATS.size, 2)
        sec, kib = t.b.STATS.unpack(h.read())
        if not 0 < sec < 3600 or not 1 < kib < 128 * 2**20:
            raise ValueError("Invalid capture measurements")


def paths(model):
    return [marker(model).with_suffix(f".{i}.bin") for i in range(N // PART)]


def checked(model, file=None):
    doc = t.j.c.load(file or marker(model), config(model))
    files = paths(model)
    for path, (sha, sec) in zip(files, doc["parts"], strict=True):
        if not 0 < sec < 7200 or checksum(path) != sha:
            raise ValueError("Changed paired capture")
        validate(path)
    return files


def run(model):
    dest = marker(model)
    if dest.is_file():
        return checked(model)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(model)
    seq = inputs()
    n, ref, files, v = gate.deployment(model)
    verify = t.t.c.tr.r.t.a.verify
    verify(ref, files)
    records = []
    for i, path in enumerate(paths(model)):
        batch = seq[i * PART : (i + 1) * PART]
        tmp, sec = t.t.execute(
            n,
            files,
            batch + [batch[k] for k in REPEATS],
            e.g.d.binary(n),
            path,
            t.b.vector(v),
        )
        validate(tmp)
        tmp.replace(path)
        records.append([checksum(path), sec])
        print("Verified final activations", model, (i + 1) * PART, flush=True)
    verify(ref, files)
    t.j.c.save(dest, cfg, {"parts": records}, lambda p: checked(model, p))


def jobs():
    from campaign import Work

    for model in MODELS:
        yield Work(
            "translate-capture-" + model,
            marker(model),
            (*t.j.c.d.job().command[:-2], SCRIPT.name, model),
            (e.g.d.BUILD, transfer.panel.SEAL, gate.marker(CUT), gate.marker(BASE)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
