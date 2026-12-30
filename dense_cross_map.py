"""Cross-width interaction swaps with independent discovery and replication."""

import math
import random
import sys
from array import array
from pathlib import Path

import dense_cross_native as net
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

c = net.cases
ROOT = c.ROOT
SEED = 373157
GUARD = "guard"
FIT, CHECK = c.FIT, c.CHECK
CAPTURE = (FIT, CHECK, GUARD)
MODES = ("interaction", "weak", "reverse", "permute", "mean")


def widths(split):
    if split not in CAPTURE:
        raise ValueError("Unknown sample")
    return [net.SMALL] if split == GUARD else [net.WIDE, net.SMALL]


def trace(split, k):
    if k not in widths(split):
        raise ValueError("Invalid capture")
    return ROOT / (split + "-" + k + ".bin")


def marker(split, step):
    widths(split)
    if step not in ("capture", "map") or (split == GUARD and step != "capture"):
        raise ValueError("Unknown stage")
    return ROOT / (split + "-" + step + ".json")


def sample(split):
    return net.n.history() if split == GUARD else c.items(split)


def setup(split):
    return {
        "program": checksum(Path(__file__)),
        "sources": {k: net.config(k) for k in widths(split)},
        "sample": digest(sample(split))
        if split == GUARD
        else read(c.SEAL)["splits"][split],
        "seed": SEED,
    }


def save(file, cfg, data, verify):
    tmp = file.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    verify(tmp)
    tmp.replace(file)


def load(file, cfg):
    doc = read(file)
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed intervention inputs")
    return doc["data"]


def captured(split, file=None):
    data = load(file or marker(split, "capture"), setup(split))
    n = len(sample(split))
    if set(data) != set(widths(split)):
        raise ValueError("Missing capture")
    for k, measure in data.items():
        path = trace(split, k)
        if (
            path.stat().st_size != n * net.stride(k) * 4
            or measure["states"] != checksum(path)
            or not 0 < measure["seconds"] < math.inf
            or len(measure["rows"]) != n
            or any(len(v) != 1 for v in measure["rows"])
        ):
            raise ValueError("Bad branch trace")
    if split != GUARD and any(
        a[0][0] != b[0][0]
        for a, b in zip(data[net.WIDE]["rows"], data[net.SMALL]["rows"], strict=True)
    ):
        raise ValueError("Changed tokenization")
    return data


def capture(split):
    file = marker(split, "capture")
    if file.exists():
        captured(split)
        return
    if split == FIT:
        net.build()
    rows = sample(split)
    cfg = setup(split)
    data = {}
    for k in widths(split):
        print("Capturing", split, k, len(rows), flush=True)
        model = cfg["sources"][k]["model"]
        if checksum(net.model(k)) != model:
            raise ValueError("Different file")
        path = trace(split, k)
        tmp = path.with_suffix(".partial")
        data[k] = net.execute(k, rows, [], tmp, split + "-" + k)
        if checksum(net.model(k)) != model:
            raise ValueError("Model changed")
        data[k]["states"] = checksum(tmp)
        tmp.replace(path)
    save(file, cfg, data, lambda f: captured(split, f))
    print("Verified", split, flush=True)


def components(rows):
    a, b, c0, d = rows
    same = array("f")
    cross = array("f")
    for u, v, w, x in zip(a, b, c0, d, strict=True):
        cross.append(((u - v) + (x - w)) * 0.25)
        same.append(((u + v) + (w + x)) * 0.25)
    return cross, same


def contrasts(wide, small, offset, layer):
    def slice_row(buffer, idx, stride):
        start = (offset + idx) * stride + layer * net.DIM
        return buffer[start : start + net.DIM]

    return components(
        [
            array(
                "d",
                (
                    x - y
                    for x, y in zip(
                        slice_row(wide, j, net.stride(net.WIDE)),
                        slice_row(small, j, net.stride(net.SMALL)),
                        strict=True,
                    )
                ),
            )
            for j in range(4)
        ]
    )


def patches(split, layers, target):
    if sys.byteorder != "little" or array("f").itemsize != 4:
        raise ValueError("Unsupported float format")
    wide, small = [
        memoryview(trace(split, k).read_bytes()).cast("f") for k in widths(split)
    ]
    order = random.Random(SEED).sample(range(net.DIM), net.DIM)
    with target.open("wb") as stream:
        for offset in range(0, len(sample(split)), 4):
            records = {l: contrasts(wide, small, offset, l) for l in set(layers)}
            xs = [records[l][0] for l in layers]
            if split == CHECK:
                v = xs[0]
                xs[2] = array("f", (-u for u in v))
                xs[3] = array("f", (v[i] for i in order))
                xs[4] = records[layers[0]][1]
            for j in range(4):
                for i, x in enumerate(xs):
                    if j in (1, 2) and not (split == CHECK and i == 4):
                        array("f", (-u for u in x)).tofile(stream)
                    else:
                        x.tofile(stream)


def selection(values):
    if len(values) != net.DEPTH or not all(map(math.isfinite, values)):
        raise ValueError("Missing causal measurements")
    first = max(range(net.DEPTH), key=values.__getitem__)
    weak = min(
        (i for i in range(net.DEPTH) if i != first), key=lambda i: abs(values[i])
    )
    return [first, weak]


def movement(rows, items):
    def gap(r):
        return r[2] - r[3]

    return [
        sum(
            (1 if t.yes else -1) * (gap(z[j]) - gap(z[0]))
            for t, z in zip(items, rows, strict=True)
        )
        / len(items)
        for j in range(1, len(rows[0]))
    ]


def map_config(split):
    if split == FIT:
        layers = list(range(net.DEPTH))
    elif split == CHECK:
        strong, weak = measured(FIT)["pair"]
        layers = [strong, weak, strong, strong, strong]
    else:
        raise ValueError("Not a map split")
    return {
        "capture": read(marker(split, "capture"))["digest"],
        "settings": setup(split),
        "layers": layers,
    }


def measured(split, file=None):
    cfg = map_config(split)
    doc = load(file or marker(split, "map"), cfg)
    rows = doc["rows"]
    baseline = load(marker(split, "capture"), cfg["settings"])[net.SMALL]["rows"]
    if (
        len(rows) != len(sample(split))
        or not 0 < doc["seconds"] < math.inf
        or any(
            len(z) != 1 + len(cfg["layers"]) or z[:1] != a
            for z, a in zip(rows, baseline, strict=True)
        )
    ):
        raise ValueError("Unpatched scores changed")
    values = movement(rows, sample(split))
    if doc["movement"] != values or (split == FIT and doc["pair"] != selection(values)):
        raise ValueError("Changed ranking")
    return doc


def measure(split):
    file = marker(split, "map")
    if file.exists():
        measured(split)
        return
    captured(split)
    cfg = map_config(split)
    model = cfg["settings"]["sources"][net.SMALL]["model"]
    if checksum(net.model(net.SMALL)) != model:
        raise ValueError("Invalid compact recipient")
    tmp = file.with_suffix(".patch")
    layers = cfg["layers"]
    rows = sample(split)
    print("Building", split, len(layers) * len(rows), "interventions", flush=True)
    patches(split, layers, tmp)
    data = net.execute(net.SMALL, rows, layers, tmp, split + "-map")
    tmp.unlink()
    if checksum(net.model(net.SMALL)) != model:
        raise ValueError("Changed recipient")
    values = movement(data["rows"], rows)
    data["movement"] = values
    if split == FIT:
        data["pair"] = selection(values)
    save(file, cfg, data, lambda f: measured(split, f))
    print(
        "Verified",
        split,
        data.get("pair", []),
        [round(v, 5) for v in values],
        flush=True,
    )


def jobs():
    from campaign import Work

    yield Work(
        "cross-panel", c.SEAL, ("python3", "dense_cross_cases.py"), (net.n.OBSERVED,)
    )
    prev = c.SEAL
    for s, step in (
        (FIT, "capture"),
        (FIT, "map"),
        (CHECK, "capture"),
        (CHECK, "map"),
        (GUARD, "capture"),
    ):
        yield Work(
            "cross-" + s + "-" + step,
            marker(s, step),
            (*net.n.job().command[:-1], "dense_cross_map.py", step, s),
            (prev, c.SEAL),
        )
        prev = marker(s, step)


if __name__ == "__main__":
    {"capture": capture, "map": measure}[sys.argv[1]](sys.argv[2])
