"""Write and independently read one precision per projection, with an exact global budget."""

import sys
from functools import cache
from pathlib import Path

import dense_reasoning_drift as d
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = d.ROOT / "physical"
z, r, b, c = d.z, d.r, d.b, d.codec
MODE = b.DIRECT
MAGIC = b"MATPREC01"
# Nine-byte header, one byte per matrix, no permutation table.
BYTES = z.BYTES - r.DEPTH * r.WIDTH * 2 + d.N + d.N * r.WIDTH * 3072 // 8


def validate(bits, count):
    if (
        len(bits) != count
        or any(x not in d.BITS for x in bits)
        or sum(bits) != 5 * count
    ):
        raise ValueError("Unbalanced projection budget")


def transform(body, handle, order=None, bits=None):
    import torch

    save = order is not None
    count = len(body.layers) * 3
    if save:
        validate(order, count)
        handle.write(MAGIC + bytes(order))
    else:
        if handle.read(len(MAGIC)) != MAGIC:
            raise ValueError("Invalid matrix header")
        order = list(handle.read(count))
        validate(order, count)
    num = 0
    for w, p in c.tensors(body):
        num += w.numel()
        if p != 16:
            c.matrix(handle, w, p, save)
        elif save:
            handle.write(c.raw(w))
        else:
            w.copy_(c.unpack(handle, w.numel(), torch.bfloat16, w.device))
    matrices = [w for layer in body.layers for w in c.ordered(layer.mlp)]
    for w, p in zip(matrices, order, strict=True):
        if w.shape != matrices[0].shape:
            raise ValueError("Unequal projection costs")
        num += w.numel()
        c.matrix(handle, w, p, save)
    if num != sum(w.numel() for w in body.parameters()) or (
        not save and handle.read(1)
    ):
        raise ValueError("Incomplete or oversized model")
    return num


@cache
def codec():
    unit = isolated(c)
    unit.transform = transform
    return unit


def build(path, arm):
    from rule_cross import signature

    if signature(b.SMALL) != b.SOURCES[b.SMALL]:
        raise ValueError("Original source changed")
    plan = d.checked()["layouts"][arm]
    engine = b.infer.Student(direct=True)
    if (
        codec().write(path, engine, plan, None) != z.TEXT
        or (path / "text.bin").stat().st_size != BYTES
    ):
        raise ValueError("Unexpected size")
    return z.token_fingerprint(engine.tok)


def check_size(data):
    # The earlier four-bit study capped the entire package at two GiB.
    # Here constrain the independent tokenizer and configuration overhead.
    if (
        data["weights"] != BYTES
        or not 0 < data["package"] - BYTES < 32 * 2**20
        or data["parameters"] != z.TEXT
        or data["peak"] < z.TEXT * 2
        or not 0 < data["load"] < 3600
        or len(data["model"]) != 64
    ):
        raise ValueError("Unexpected five-bit model size or load")


@cache
def study():
    unit = isolated(z)
    unit.ROOT, unit.ARMS, unit.BYTES, unit.codec, unit.build = (
        ROOT,
        d.ARMS,
        BYTES,
        codec(),
        build,
    )
    original = unit.config

    @cache
    def config(arm, mode):
        if mode != MODE or arm not in d.ARMS:
            raise ValueError("Expected direct projection test")
        return {
            **original(arm, mode),
            "driver_update": checksum(SCRIPT),
            "calibration": read(d.DONE)["digest"],
            "bits": d.checked()["layouts"][arm],
        }

    def validated(arm, mode, file=None):
        data = b.ref.STORE.load(file or unit.marker(arm, mode), config(arm, mode))
        if set(data) != {
            "weights",
            "package",
            "model",
            "parameters",
            "peak",
            "load",
            "forms",
        }:
            raise ValueError("Invalid matrix record")
        check_size(data)
        trials = [unit.stage(arm, s) for s in b.FORMS]
        if data["forms"] != [read(t.marker(mode))["digest"] for t in trials]:
            raise ValueError("Changed generations")
        for trial in trials:
            values = trial.checked(mode)
            if any(
                n != b.ref.limit(mode)
                for _, n, stop in values[1] + values[2]
                if not stop
            ):
                raise ValueError("Short unfinished generation")
        return data

    unit.config, unit.validated = config, validated
    return unit


def jobs():
    from campaign import Work

    for arm in (d.FLAT, d.SELF, d.SHUFFLE, d.TEACHER):
        yield Work(
            "reasoning-matrix-" + arm,
            study().marker(arm, MODE),
            ("env", "REASONING_SHM=3g", "./torch-run", SCRIPT.name, arm),
            (d.DONE, b.receipt(b.SMALL, MODE)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) != 2:
            raise ValueError("One allocation required")
        print(
            "Verified physical file",
            sys.argv[1],
            study().run(sys.argv[1], MODE)["weights"],
        )
