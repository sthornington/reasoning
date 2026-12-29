"""Interpolate the installed second input factors in place on private file copies."""

import math
import shutil

import rule_stride_cpu as cpu
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

p = cpu.p
ROOT = cpu.ROOT
PARENT = p.PARENT
DONE = ROOT / "adapters.json"
ARMS = ("eighth-own", "eighth-source", "eighth-permuted")
SCALES = {
    ARMS[0]: (p.ARMS[0], 0.125),
    "eighth-reverse": (p.ARMS[0], -0.125),
    ARMS[2]: (p.ARMS[2], 0.125),
    ARMS[1]: (p.ARMS[1], 0.125),
    "quarter-own": (p.ARMS[0], 0.25),
    "half-own": (p.ARMS[0], 0.5),
}
SITES = [20, 21, 22, 24]


def path(name):
    if name not in SCALES:
        raise ValueError("Unexpected scale")
    return ROOT / (name + ".gguf")


def job():
    from campaign import Work

    return Work("rule-stride-files", DONE, ("./torch-run", "rule_stride.py"), (p.DONE,))


def config():
    data = p.checked()
    if [v[0] for v in data["sites"] if v[3] is not None] != SITES:
        raise ValueError("Changed layer selection")
    return {
        "version": 1,
        "parent": p.config()["parent"],
        "prior": digest(data),
        "scales": {name: list(pair) for name, pair in SCALES.items()},
    }


def effective(a, b):
    import numpy as np

    a, b = a.astype("f8"), b.astype("f8")
    value = 4 * np.sum((b.T @ b) * (a @ a.T))
    if not value >= 0:
        raise ValueError("Negative norm")
    return math.sqrt(value)


def interpolate(a, d, b, fraction):
    import numpy as np

    r = p.c.RANK
    if not np.array_equal(a[:r], d[:r]) or len(a) != 2 * r or b.shape[1] != len(a):
        raise ValueError("Unexpected parent")
    target = (a.astype("f4") + fraction * (d.astype("f4") - a.astype("f4"))).astype(
        a.dtype
    )
    initial = d[r:].astype("f4") - a[r:].astype("f4")
    delta = target[r:].astype("f4") - a[r:].astype("f4")
    size = effective(delta, b[:, r:])
    error = effective(delta - fraction * initial, b[:, r:]) / abs(fraction)
    if (
        not np.isfinite(target).all()
        or not abs(size / abs(fraction) - 1) < 0.01
        or not error < 0.01
    ):
        raise ValueError("Unmatched rounded edit")
    return target, [size, error]


def layout(gg, file):
    book = gg.GGUFReader(str(file))
    if (
        len(book.tensors) != 52
        or float(book.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 128
    ):
        raise ValueError("Not a Shield adapter")
    return book, {v.name: v for v in book.tensors}


def export(gg, base, book, items, name):
    import numpy as np

    source, step = SCALES[name]
    other, changed = layout(gg, p.path(source))
    if items.keys() != changed.keys() or bytes(book.data[: book.data_offset]) != bytes(
        other.data[: other.data_offset]
    ):
        raise ValueError("Different directories")
    tmp = path(name).with_suffix(".tmp.gguf")
    shutil.copyfile(base, tmp)
    metrics = []
    with tmp.open("r+b") as stream:
        for i in p.SITES:
            key = p.m.base.b.f.o.names(i)[2]
            a, b = (items[key + ext] for ext in (".lora_a", ".lora_b"))
            d = changed[a.name].data
            if not np.array_equal(b.data, changed[b.name].data):
                raise ValueError("Modified output factor")
            if i not in SITES:
                if not np.array_equal(a.data, d):
                    raise ValueError("Unexpected layer changed")
                continue
            new, rec = interpolate(a.data, d, b.data, step)
            stream.seek(a.data_offset + a.n_bytes // 2)
            stream.write(new[p.c.RANK :].tobytes())
            metrics.append([i, *rec])
    # Compare every byte outside the four selected row ranges, including padding.
    saved, out = layout(gg, tmp)
    cursor = 0
    for v in sorted(items.values(), key=lambda u: u.data_offset):
        if v.name not in {p.m.base.b.f.o.names(i)[2] + ".lora_a" for i in SITES}:
            continue
        z = out[v.name]
        start = v.data_offset + v.n_bytes // 2
        if not np.array_equal(book.data[cursor:start], saved.data[cursor:start]):
            raise ValueError("Collateral changes")
        expected = (
            v.data.astype("f4")
            + step * (changed[v.name].data.astype("f4") - v.data.astype("f4"))
        ).astype(v.data.dtype)
        if not np.array_equal(z.data, expected):
            raise ValueError("Reload failed")
        cursor = v.data_offset + v.n_bytes
    if not np.array_equal(book.data[cursor:], saved.data[cursor:]):
        raise ValueError("Changed final bytes")
    tmp.replace(path(name))
    return {
        "sha256": checksum(path(name)),
        "bytes": path(name).stat().st_size,
        "changes": metrics,
    }


def validate(files, size):
    if set(files) != set(SCALES) or len({v["sha256"] for v in files.values()}) != len(
        SCALES
    ):
        raise ValueError("Missing control")
    for key, record in files.items():
        if size != record["bytes"] or [r[0] for r in record["changes"]] != SITES:
            raise ValueError("Changed model size or sites")
        for _, norm, error in record["changes"]:
            if not abs(norm / abs(SCALES[key][1]) - 1) < 0.01 or not 0 <= error < 0.01:
                raise ValueError("Incorrect edit")
    for j in range(4):
        sizes = [files[k]["changes"][j][1] for k in (*ARMS, "eighth-reverse")]
        if max(sizes) / min(sizes) >= 1.01:
            raise ValueError("Unmatched controls")


def checked(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    files = data["files"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Changed export")
    validate(files, p.narrow.path(PARENT).stat().st_size)
    for k, v in files.items():
        if checksum(path(k)) != v["sha256"] or path(k).stat().st_size != v["bytes"]:
            raise ValueError("Changed weights")
    return data


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    base = p.narrow.path(PARENT)
    gg = p.m.base.tensors.library()
    book, items = layout(gg, base)
    files = {k: export(gg, base, book, items, k) for k in SCALES}
    data = {"files": files}
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    for k, r in files.items():
        print(k, r["bytes"], max(x[2] for x in r["changes"]))


if __name__ == "__main__":
    run()
