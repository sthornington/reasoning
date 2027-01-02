"""Physically end the fixed action model after the decision or one block later."""

import math
import struct
from contextlib import contextmanager
from pathlib import Path

import dense_three_operand_delta as f
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
n = f.n
export = n.z.export
pack = export.pack
ROOT = f.ROOT / "prefix"
SITE = 10
FULL, EDGE, BUFFER, RESTORE = ARMS = ("full", "edge", "buffer", "restore")
DEPTH = {FULL: 15, EDGE: 11, BUFFER: 12, RESTORE: 15}
BLOCK_KEY = "mistral3.block_count"


def layout(header, items, adapter, depth):
    if depth not in DEPTH.values() or len(items) != (24 if adapter else 137):
        raise ValueError("Unknown source directory")
    pos = pack.unique(header, items[0].name)
    meta = bytearray(header[:pos])
    if not adapter:
        where = pack.unique(meta, BLOCK_KEY) + 8 + len(BLOCK_KEY)
        if struct.unpack_from("<II", meta, where) != (4, 15):
            raise ValueError("Wrong source depth")
        struct.pack_into("<I", meta, where + 4, depth)
        key = pack.KEY
        where = pack.unique(meta, key) + 8 + len(key)
        kind, sub, count, *sizes = struct.unpack_from("<IIQ15I", meta, where)
        if (kind, sub, count) != (9, 4, 15):
            raise ValueError("Wrong width vector")
        meta[where : where + 16 + 4 * count] = struct.pack(
            f"<IIQ{depth}I", 9, 4, depth, *sizes[:depth]
        )
    selected = []
    total = 0
    for x in items:
        stop = x.offset + 8
        record = bytearray(header[pos:stop])
        pos = stop
        name = x.name.encode()
        if (
            not record.startswith(struct.pack("<Q", len(name)) + name)
            or struct.unpack_from("<Q", record, len(record) - 8)[0] != x.position
        ):
            raise ValueError("Wrong tensor record")
        if x.name.startswith("blk."):
            idx = int(x.name.split(".")[1])
            if idx not in range(15):
                raise ValueError("Unrecognized block")
            if idx >= depth:
                continue
        elif adapter or x.name not in {"output_norm.weight", "token_embd.weight"}:
            raise ValueError("Unrecognized shared weights")
        struct.pack_into("<Q", record, len(record) - 8, total)
        meta.extend(record)
        selected.append(x)
        total += x.size
    struct.pack_into("<Q", meta, 8, len(selected))
    meta += bytes(-len(meta) % 32)
    if not adapter and len(selected) != 2 + 9 * depth:
        raise ValueError("Wrong number of tensors")
    if depth == 15 and meta != header:
        raise ValueError("Changed original directory")
    return bytes(meta), selected


def write(source, path, adapter, depth):
    with source.open("rb") as fp, path.open("xb") as out:
        old, items = pack.inspect(fp, adapter)
        header, selected = layout(old, items, adapter, depth)
        out.write(header)
        for x in selected:
            fp.seek(len(old) + x.position)
            todo = x.size
            while todo:
                buf = fp.read(min(todo, 2**20))
                if not buf:
                    raise ValueError("Truncated weight")
                out.write(buf)
                todo -= len(buf)
    # Verify every retained byte after reopening both files.
    with source.open("rb") as fp, path.open("rb") as inp:
        if inp.read(len(header)) != header:
            raise ValueError("Changed directory")
        for x in selected:
            fp.seek(len(old) + x.position)
            todo = x.size
            while todo:
                buf = fp.read(min(todo, 2**20))
                if not buf or inp.read(len(buf)) != buf:
                    raise ValueError("Changed tensor")
                todo -= len(buf)
        if inp.read(1):
            raise ValueError("Surplus tensor bytes")
    return (
        checksum(path),
        path.stat().st_size,
        sum(math.prod(x.shape) for x in selected),
    )


@contextmanager
def opened(files, arm):
    depth = DEPTH[arm]
    parent = export.engine().deployment(f.MODEL)[1]
    export.verify(parent, files)
    with export.prior.folder() as out:
        a, b = [
            write(x, y, i, depth)
            for i, (x, y) in enumerate(zip(files, out, strict=True))
        ]
        row = {
            "model": a[0],
            "adapter": b[0],
            "parameters": a[2] + b[2],
            "bytes": a[1] + b[1],
        }
        if depth == 15 and row != parent:
            raise ValueError("Original files changed")
        if depth < 15 and (
            row["parameters"] >= parent["parameters"] or row["bytes"] >= parent["bytes"]
        ):
            raise ValueError("No physical cut")
        if f.c.location(f.MODEL, f.c.DEEP) != SITE:
            raise ValueError("Readout moved")
        export.verify(row, out)
        yield out, row
        export.verify(row, out)
    export.verify(parent, files)


def program(kind):
    code = n.program(kind)
    for a, b in [
        ("constexpr bool gpu=true;", "const bool gpu=threads==4;"),
        (
            'check(model && llama_model_n_layer(model) == 15, "Unexpected model");',
            """const int depth=model ? llama_model_n_layer(model) : 0;
    check(depth==15 || depth==11 || depth==12,"Unexpected depth");""",
        ),
        ("layer>=0 && layer<15", "layer==10 && layer<depth"),
        ("probe.count==15", "probe.count==depth"),
        ('const bool capture=mode=="capture";', "const bool capture=false;"),
    ]:
        if code.count(a) != 1:
            raise ValueError("Unexpected native source")
        code = code.replace(a, b)
    return code


backend = isolated(n.runner.backend)
backend.ROOT, backend.SCRIPT, backend.program = ROOT / "native", SCRIPT, program
native = backend.native(n.runner.TOOLS)


def job():
    from dataclasses import replace

    base = next(n.jobs())
    return replace(
        base,
        key="action-prefix-build",
        marker=native.BUILD,
        command=(*base.command[:-2], SCRIPT.name),
        requires=(n.native.BUILD,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        native.build()
        native.built()
