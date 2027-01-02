"""Independently write, reload and test adaptive down projections at unchanged bytes."""

import sys
from functools import cache
from pathlib import Path

import dense_reasoning_trade as t
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
z, b, r = t.z, t.b, t.r
c = z.codec
ROOT = t.ROOT / "physical"
MAGIC = b"OUTPUT001"
MODE = b.DIRECT


def pack_order(ids, k):
    import torch

    n = ids.numel()
    if (
        n < 14
        or n > 2**14
        or ids.ndim != 1
        or ids.dtype != torch.long
        or not 0 <= k <= n // 2
        or not torch.equal(ids.sort().values, torch.arange(n, device=ids.device))
    ):
        raise ValueError("Not a channel order")
    out = ids.short()
    for i in range(14):
        out[i] |= ((k >> i) & 1) << 14
    return out


def parse_order(raw):
    import torch

    if raw.dtype != torch.int16 or raw.ndim != 1 or len(raw) < 14:
        raise ValueError("Invalid layout")
    ids = raw.long() & 16383
    k = sum(((x >> 14) & 1) << i for i, x in enumerate(raw[:14].tolist()))
    if not torch.equal(pack_order(ids, k), raw):
        raise ValueError("Invalid trade flags")
    return ids, k


def transform(body, stream, order=None, bits=None):
    import torch

    save = order is not None
    if save:
        if bits != c.MIXED or len(order) != len(body.layers):
            raise ValueError("Invalid policy")
        stream.write(MAGIC)
    elif stream.read(len(MAGIC)) != MAGIC:
        raise ValueError("Wrong format")
    count = 0
    for weight, precision in c.tensors(body):
        count += weight.numel()
        if precision != 16:
            c.matrix(stream, weight, precision, save)
        elif save:
            stream.write(c.raw(weight))
        else:
            weight.copy_(
                c.unpack(stream, weight.numel(), torch.bfloat16, weight.device)
            )
    for i, block in enumerate(body.layers):
        gate, up, down = c.ordered(block.mlp)
        if gate.shape != up.shape or gate.shape != down.shape:
            raise ValueError("Unpaired projections")
        count += gate.numel() * 3
        if save:
            ids, k = order[i]
            stream.write(c.raw(pack_order(ids, k)))
        else:
            ids, k = parse_order(c.unpack(stream, len(gate), torch.int16, "cpu"))
        ids = ids.to(gate.device)
        c.matrix(stream, gate, 4, save)
        c.matrix(stream, up, 4, save)
        n = len(gate)
        for columns, p in ((ids[:k], 5), (ids[k : n - k], 4), (ids[n - k :], 3)):
            if not len(columns):
                continue
            part = (
                down.index_select(0, columns)
                if save
                else down.new_empty((len(columns), down.shape[1]))
            )
            c.matrix(stream, part, p, save)
            if not save:
                down.index_copy_(0, columns, part)
    if count != sum(v.numel() for v in body.parameters()) or (
        not save and stream.read(1)
    ):
        raise ValueError("Incomplete or oversized text model")
    return count


@cache
def codec():
    m = isolated(c)
    m.transform = transform
    return m


def build(folder, arm):
    import numpy as np
    import torch

    from rule_cross import signature

    data = t.checked()
    if signature(b.SMALL) != b.SOURCES[b.SMALL]:
        raise ValueError("Unexpected source")
    engine = b.infer.Student(direct=True)
    ids = torch.from_numpy(
        np.fromfile(t.marker(arm), dtype="<i2").reshape(r.DEPTH, r.WIDTH)
    ).long()
    layout = [
        (row, layer[arm][0]) for row, layer in zip(ids, data["layers"], strict=True)
    ]
    if (
        codec().write(folder, engine, layout, c.MIXED) != z.TEXT
        or (folder / "text.bin").stat().st_size != z.BYTES
    ):
        raise ValueError("Model size changed")
    return z.token_fingerprint(engine.tok)


@cache
def study():
    unit = isolated(z)
    unit.ROOT, unit.ARMS, unit.codec, unit.build = ROOT, t.ARMS, codec(), build
    original = unit.config

    @cache
    def config(arm, mode):
        if mode != MODE or arm not in t.ARMS:
            raise ValueError("Unrecognized intervention")
        t.checked()
        return {
            **original(arm, mode),
            "driver_update": checksum(SCRIPT),
            "projection": [3, 4, 5],
            "bits": [4, 4],
            "layout": read(t.DONE)["digest"],
            "source_fit": t.config(),
        }

    unit.config = config
    return unit


def jobs():
    from campaign import Work

    for arm in (t.BOTH, t.SHAM, t.LIVE, t.SIGNAL):
        yield Work(
            "reasoning-adaptive-" + arm,
            study().marker(arm, MODE),
            ("./torch-run", SCRIPT.name, arm),
            (t.DONE, z.marker(z.UNIFORM, MODE)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) != 2:
            raise ValueError("Expected one allocation")
        print("Verified adaptive student", study().run(sys.argv[1], MODE))
