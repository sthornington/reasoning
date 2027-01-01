"""Compile the difference of two four-row weight edits into a local readout."""

import math
import struct
from pathlib import Path

import dense_three_local_runner as runner
from binding_portable import checksum
from width_study import read

base = runner.base
prior, cut = base.fit, base.cut
SCRIPT = Path(__file__)
ROOT = runner.ROOT / "weights"
READY = ROOT / "files.json"
BASE, FULL, PAIRS, VALUE, GATE, MEAN, RESET = ORDER = (
    "zero",
    "joint",
    "pairs",
    "values",
    "gates",
    "one",
    "restore",
)
W, H = prior.w.W, prior.w.H
ROW = struct.Struct(f"<{4 * W}e")
STORE = cut.parent.STORE


def head(a):
    if a not in ORDER:
        raise ValueError("Unregistered projection")
    return ROOT / ((BASE if a == RESET else a) + ".head")


def config():
    return {
        "script": checksum(SCRIPT),
        "late": read(prior.tx.fit.READY)["digest"],
        "ridge": read(prior.READY)["digest"],
        "parents": [
            read(base.marker(base.PANEL, a))["config"]["original"]["model"]
            for a in (prior.BASE, prior.FULL)
        ],
        "head": read(base.marker(base.PANEL, prior.BASE))["config"]["head"],
    }


def projection(src, dst, offsets, channels):
    # LoRA alpha=2 and rank=4. The two B matrices select exactly these channels.
    g, u = offsets
    if (
        not 0 <= g < g + ROW.size <= u < u + ROW.size <= len(src)
        or src[:g] != dst[:g]
        or src[g + ROW.size : u] != dst[g + ROW.size : u]
        or src[u + ROW.size :] != dst[u + ROW.size :]
        or len(src) != len(dst)
        or len(channels) != 4
        or sorted(set(channels)) != list(channels)
        or not 0 <= channels[0] < channels[-1] < H
    ):
        raise ValueError("Unexpected parent difference")
    select = bytearray(H * 8)
    for i, channel in enumerate(channels):
        struct.pack_into("<e", select, 8 * channel + 2 * i, 1.0)

    def change(offset):
        end = offset + ROW.size
        if src[end : end + len(select)] != select:
            raise ValueError("Wrong channel map")
        x, y = ROW.unpack_from(src, offset), ROW.unpack_from(dst, offset)
        delta = [(b - a) * 0.5 for a, b in zip(x, y, strict=True)]
        if not any(delta) or not all(map(math.isfinite, delta)):
            raise ValueError("Invalid first-step change")
        return delta

    return change(g), change(u)


def shrink(gate, value):
    if len(gate) != 4 * W or len(value) != 4 * W:
        raise ValueError("Missing projection")
    pair = [(gate[i] - gate[(3 - i // W) * W + i % W]) / 2 for i in range(2 * W)]
    mean = [sum(value[i::W]) / 4 for i in range(W)]

    def error(old, new):
        num = sum((x - y) ** 2 for x, y in zip(old, new, strict=True))
        den = sum(x * x for x in old)
        return math.sqrt(num / den)

    expanded = pair + [-x for x in pair[W:]] + [-x for x in pair[:W]]
    return pair, mean, [error(gate, expanded), error(value, mean * 4)]


def encode(gate, value):
    ng, nu = len(gate), len(value)
    if (
        ng not in (0, 2 * W, 4 * W)
        or nu not in (0, W, 4 * W)
        or not ng + nu
        or not all(map(math.isfinite, gate + value))
    ):
        raise ValueError("Unexpected projection")
    return struct.pack(f"<ii{ng + nu}f", ng // W, nu // W, *gate, *value)


def materials():
    cfg = config()
    old, new = cfg["parents"]
    source, target = prior.tx.fit.path(prior.BASE), prior.path(prior.FULL)
    delivery = cut.head(cut.FULL)
    if (
        old["adapter"] != checksum(source)
        or new["adapter"] != checksum(target)
        or old["model"] != new["model"]
        or old["adapter"] != read(prior.tx.fit.READY)["data"]["files"][prior.BASE]
        or new["adapter"] != read(prior.READY)["data"]["files"][prior.FULL]
        or checksum(delivery) != cfg["head"]
        or old["bytes"] != new["bytes"]
        or old["parameters"] != new["parameters"]
    ):
        raise ValueError("Wrong first-step parents")
    raw = delivery.read_bytes()
    gates, values = projection(
        source.read_bytes(),
        target.read_bytes(),
        read(prior.READY)["data"]["offsets"],
        struct.unpack_from("<4i", raw),
    )
    pair, mean, error = shrink(gates, values)
    payload = {
        BASE: ([], [0.0] * W),
        FULL: (gates, values),
        PAIRS: (pair, mean),
        VALUE: ([], values),
        GATE: (gates, []),
        MEAN: ([], mean),
    }
    return {k: raw + encode(*x) for k, x in payload.items()}, error


def checked(file=READY):
    doc = STORE.load(file, config())
    parts, error = materials()
    if doc["error"] != error or doc["files"] != {a: checksum(head(a)) for a in parts}:
        raise ValueError("Local weights changed")
    for a, data in parts.items():
        if head(a).read_bytes() != data:
            raise ValueError("Wrong saved projection")
    return doc


def deployment(a):
    head(a)
    return prior.deployment(prior.BASE)


def run():
    if READY.exists():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    parts, error = materials()
    for a, data in parts.items():
        head(a).write_bytes(data)
    doc = {"error": error, "files": {a: checksum(head(a)) for a in parts}}
    STORE.save(READY, config(), doc, checked)
    print("Verified local files, relative gate and value errors", error, flush=True)


def job():
    from campaign import Work

    return Work(
        "local-compile",
        READY,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (prior.tx.fit.READY, prior.READY, base.marker(base.PANEL, prior.RESET)),
    )


if __name__ == "__main__":
    run()
