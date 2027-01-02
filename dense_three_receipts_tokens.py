"""Learn a shared vocabulary-space residual correction from supervised training tokens."""

import struct
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_receipts_trial as trial
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
f, n, q, z = trial.fit, trial.n, trial.q, trial.z
ROOT = q.ROOT / "direction"
DONE = ROOT / "verified.json"
UNIT, GAIN, SHAM = ARMS = ("unit", "gain", "permuted")
SCALES = {UNIT: 1, GAIN: 4, SHAM: 4}


def head(a):
    if a not in ARMS:
        raise ValueError("Unknown vocabulary edit")
    return ROOT / (a + ".delta")


def config():
    return {
        "script": checksum(SCRIPT),
        "training": read(f.DONE)["digest"],
        "loss": checksum(f.SCRIPT),
        "parent": z.pack.rank.fit.checked()["files"][z.pack.rank.fit.BASE]["model"],
        "scales": SCALES,
    }


def rows(ids):
    import numpy as np

    import bit_tensors

    gg = bit_tensors.library()
    src = z.pack.rank.fit.parent()[0]
    if checksum(src) != config()["parent"]:
        raise ValueError("Changed vocabulary")
    with src.open("rb") as stream:
        header, items = z.pack.inspect(stream, False)
        table = {a.name: a for a in items}
        if "output.weight" in table:
            raise ValueError("Expected tied output")
        scale = table["output_norm.weight"]
        mat = table["token_embd.weight"]
        if mat.shape[:2] != (n.D, 131072) or mat.kind != 11 or scale.kind != 0:
            raise ValueError("Unexpected vocabulary format")
        stream.seek(len(header) + scale.position)
        norm = np.frombuffer(stream.read(scale.size), dtype="<f4")
        step = mat.size // 131072
        raw = []
        for token in ids:
            stream.seek(len(header) + mat.position + step * token)
            raw.append(stream.read(step))
        packed = np.frombuffer(b"".join(raw), dtype=np.uint8).reshape(len(ids), step)
        decoded = gg.quants.dequantize(
            packed, gg.GGMLQuantizationType(mat.kind)
        ).reshape(len(ids), n.D)
    return z.f.normalize(decoded.astype(float) * norm)


def compute():
    import numpy as np

    records, x, _ = f.states()
    labels = [r[2] for r in records]
    codes = sorted(set(labels))
    if len(codes) != 11 or 2 not in codes:
        raise ValueError("Expected ten digit IDs and a stop")
    directions = rows(codes)
    y = directions[[codes.index(v) for v in labels]]
    shuffled = f.shuffle(records)
    result = {}
    for a in ARMS:
        target = y[shuffled] if a == SHAM else y
        w, bias, offset = f.mapping(x, SCALES[a] * target, f.b.RANK)
        buf = np.concatenate([w.ravel(), bias.ravel(), offset]).astype("<f4")
        if buf.size != f.COUNT or not np.isfinite(buf).all():
            raise ValueError("Wrong map")
        result[a] = struct.pack("<i", f.b.RANK) + buf.tobytes()
    return result


@cache
def checked(file=DONE):
    f.checked()
    doc = n.STORE.load(file, config())
    for a in ARMS:
        if checksum(head(a)) != doc[a] or head(a).stat().st_size != f.SIZE:
            raise ValueError("Changed edit")
    return doc


def run():
    if DONE.exists():
        return checked()
    f.checked()
    cfg = config()
    variants = compute()
    if variants != compute():
        raise ValueError("Unstable supervised fit")
    ROOT.mkdir(exist_ok=True, parents=True)
    for a, buf in variants.items():
        head(a).write_bytes(buf)
    n.STORE.save(DONE, cfg, {a: checksum(head(a)) for a in variants}, checked)
    print("Verified vocabulary updates", len(variants), f.SIZE, flush=True)


def job():
    task = f.job()
    return replace(
        task,
        key="receipts-open-tokens",
        marker=DONE,
        command=(*task.command[:-1], "--receipt-tokens"),
        requires=(f.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
