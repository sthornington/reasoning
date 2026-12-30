"""Separate the effect of the final two feed-forward edits from upstream changes."""

import math
import shutil
import sys
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_tile_trace as d
from binding_portable import checksum
from width_study import read

b, t, c = d.b, d.t, d.c
ROOT = d.ROOT / "tail"
READY = ROOT / "account.json"
TAIL = {k for k, (i, _) in b.TARGETS.items() if i >= 24}
ARMS = {
    k + "-" + name: order
    for k in b.m.ARMS
    for name, order in (("early", (k, b.BASE)), ("late", (b.BASE, k)))
}


def config():
    return {
        "driver": checksum(Path(__file__)),
        "trace": checksum(Path(d.__file__)),
        "records": {k: read(d.marker(k))["digest"] for k in d.ORDER},
        "exports": read(b.DONE)["digest"],
    }


def validate_ranges(ranges):
    n = b.f.HIDDEN * (b.f.WIDTH // 256) * b.f.PACKED
    starts = sorted(ranges.values())
    if (
        set(ranges) != TAIL
        or len(starts) != 6
        or starts[0] <= 0
        or starts[-1] + n > b.p.SIZE
        or any(y - x < n for x, y in pairwise(starts))
    ):
        raise ValueError("Invalid tail positions")
    return n


def checked(path=READY):
    doc = c.load(path, config())
    validate_ranges(doc["offsets"])
    if set(doc["terms"]) != set(b.m.ARMS):
        raise ValueError("Missing comparison")
    for k, vals in doc["terms"].items():
        if len(vals) != 52 or any(
            len(x) != 4 or not all(map(math.isfinite, x)) for x in vals
        ):
            raise ValueError("Invalid attribution")
        errs = [read(d.marker(x))["data"]["errors"][3][1] for x in (k, b.BASE)]
        if not math.isclose(sum(map(sum, vals)) / 4, errs[0] - errs[1], abs_tol=1e-10):
            raise ValueError("Residual decomposition did not close")
    return doc


def differences(x, site):
    import numpy as np

    return np.stack(b.m.changes(x[:, site, :].astype("d"), False))


def terms(wide, start, edited, end=51):
    import numpy as np

    def dot(x, y):
        return np.einsum("ijk,ijk->i", x, y)

    ref = differences(wide, end)
    norms = dot(ref, ref)
    if not np.all(norms > 0):
        raise ValueError("Missing matched signal")
    final = differences(edited, end) + differences(start, end) - 2 * ref
    prev = 0
    rows = []
    for j in range(end + 1):
        delta = differences(edited, j) - differences(start, j)
        rows.append((dot(delta - prev, final) / norms).tolist())
        prev = delta
    return rows


def account():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    b.files(verify=True)
    offsets = {}
    for k in (b.BASE, *b.m.ARMS):
        view = b.reader(bit_tensors.library(), b.path(k))
        pos = {z.name: int(z.data_offset) for z in view.tensors if z.name in TAIL}
        n = validate_ranges(pos)
        if (offsets and pos != offsets) or any(
            z.n_bytes != n or z.tensor_type.name != "Q3_K"
            for z in view.tensors
            if z.name in TAIL
        ):
            raise ValueError("Incompatible tail")
        offsets = pos
        del view
    vectors = {}
    for k in d.ORDER:
        d.checked(k)
        raw = np.memmap(
            d.marker(k).with_suffix(".bin"),
            mode="r",
            dtype="f",
            shape=(256, c.trace.STRIDE // 4),
        )
        vectors[k] = raw[:, : 52 * 3072].reshape(256, 52, 3072)
    parts = {k: terms(vectors[d.WIDE], vectors[b.BASE], vectors[k]) for k in b.m.ARMS}
    c.save(READY, cfg, {"offsets": offsets, "terms": parts}, checked)
    print("Verified six tensors and three decompositions")


def marker(key):
    if key not in ARMS:
        raise ValueError("Unregistered cross")
    return ROOT / (key + ".json")


def swap(target, source, offsets):
    size = validate_ranges(offsets)
    with target.open("r+b") as dest, source.open("rb") as donor:
        for pos in sorted(offsets.values()):
            donor.seek(pos)
            dest.seek(pos)
            data = donor.read(size)
            if len(data) != size or dest.write(data) != size:
                raise ValueError("Incomplete exchange")
    with target.open("rb") as dest, source.open("rb") as donor:
        for pos in offsets.values():
            donor.seek(pos)
            dest.seek(pos)
            if donor.read(size) != dest.read(size):
                raise ValueError("Wrong transferred weights")


def prefix(left, right):
    with left.open("rb") as a, right.open("rb") as z:
        for j in range(256):
            a.seek(j * c.trace.STRIDE)
            z.seek(j * c.trace.STRIDE)
            n = 49 * 3072 * 4
            x = a.read(n)
            if len(x) != n or x != z.read(n):
                raise ValueError("Changed states before the first exchanged weights")


def spec(key):
    return {
        **config(),
        "role": key,
        "account": read(READY)["digest"],
        "runtime": d.config(d.WIDE),
    }


def verified(key, file=None):
    path = marker(key)
    doc = c.load(file or path, spec(key))
    raw = path.with_suffix(".bin")
    if (
        raw.stat().st_size != 256 * c.trace.STRIDE
        or checksum(raw) != doc["states"]
        or doc["model"] in b.files()["models"].values()
        or len(doc["model"]) != 64
        or len(doc["errors"]) != 2
        or not all(0 <= x < math.inf for x in doc["errors"])
    ):
        raise ValueError("Incomplete cross")
    return doc


def run(key):
    dest = marker(key)
    if dest.exists():
        return verified(key)
    offsets = checked()["offsets"]
    first, last = ARMS[key]
    cfg = spec(key)
    models = b.files()["models"]
    for k in (first, last, d.WIDE):
        d.checked(k)
    raw = dest.with_suffix(".bin")
    with TemporaryDirectory(dir=ROOT) as folder:
        tmp = Path(folder) / "cross.gguf"
        shutil.copyfile(b.path(first), tmp)
        if checksum(tmp) != models[first] or checksum(b.path(last)) != models[last]:
            raise ValueError("Wrong source model")
        swap(tmp, b.path(last), offsets)
        sha = checksum(tmp)
        c.d.capture_file(tmp, sha, c.d.inputs(), raw, held=True)
        prefix(raw, d.marker(first).with_suffix(".bin"))
        swap(tmp, b.path(first), offsets)
        if checksum(tmp) != models[first] or checksum(b.path(last)) != models[last]:
            raise ValueError("Rollback failed")
    parent = d.marker(d.WIDE).with_suffix(".bin")
    errors = [
        t.v.error(d.vectors(parent, s), d.vectors(raw, s))[1]
        for s in (25, "normalized")
    ]
    doc = {"model": sha, "states": checksum(raw), "errors": errors}
    c.save(dest, cfg, doc, lambda path: verified(key, path))
    print("Cross and rollback verified", key, errors, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "tiles-account",
        READY,
        ("./torch-run", "dense_tile_tail.py", "account"),
        (d.marker(t.RESET),),
    )
    deps = (READY,)
    for key in ARMS:
        yield Work(
            "tiles-cross-" + key,
            marker(key),
            (*c.d.job().command[:-2], "dense_tile_tail.py", key),
            deps,
        )
        deps = (READY, marker(key))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["account"]:
            account()
        else:
            run(*sys.argv[1:])
