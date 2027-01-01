"""Stream the frozen student's packed Q3_K groups into independent GGUF files."""

import hashlib
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import dense_three_early_rank as rank
from binding_portable import checksum

SCRIPT = Path(__file__)
W, BLOCK = rank.W, rank.GROUP
KEY = rank.fit.KEY
UNITS = {0: (1, 4), 1: (1, 2), 11: (256, 110), 12: (256, 144), 14: (256, 210)}
WIDTHS = (*rank.states.WIDTHS, 5120, 8448)


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple
    kind: int
    position: int
    size: int
    dim: int
    offset: int


def unique(header, name):
    tag = struct.pack("<Q", len(name)) + name.encode()
    if header.count(tag) != 1:
        raise ValueError("Not the registered model directory")
    return header.index(tag)


def inspect(source, adapter):
    """Parse only the two frozen directories. Check all shapes, padding and offsets."""
    source.seek(0)
    buf = source.read(8192 if adapter else 8 * 1024**2)
    expected = (24, 4) if adapter else (137, 38)
    if struct.unpack_from("<4sIQQ", buf) != (b"GGUF", 3, *expected):
        raise ValueError("Wrong GGUF header")
    start = "blk.0.ffn_down.weight.lora_a" if adapter else "output_norm.weight"
    cursor = unique(buf, start)
    tensors = []
    pos = 0
    for _ in range(expected[0]):
        length = struct.unpack_from("<Q", buf, cursor)[0]
        if not 1 <= length <= 96:
            raise ValueError("Unexpected tensor name")
        cursor += 8
        name = buf[cursor : cursor + length].decode("ascii")
        cursor += length
        nd = struct.unpack_from("<I", buf, cursor)[0]
        if nd != (2 if adapter else 4):
            raise ValueError("Unexpected dimensions")
        dim = cursor + 4
        shape = struct.unpack_from(f"<{nd}Q", buf, dim)
        if any(x < 1 for x in shape) or any(x != 1 for x in shape[2:]):
            raise ValueError("Unexpected shape")
        kind, stored = struct.unpack_from("<IQ", buf, dim + 8 * nd)
        cursor = dim + 8 * nd + 12
        if kind not in UNITS or stored != pos or pos % 32:
            raise ValueError("Unrecognized tensor type or offset")
        n, unit = UNITS[kind]
        if shape[0] % n:
            raise ValueError("Unaligned tensor")
        size = math.prod(shape) // n * unit
        tensors.append(Tensor(name, shape, kind, pos, size, dim, cursor - 8))
        pos += size
    end = (cursor + 31) // 32 * 32
    if (
        len({t.name for t in tensors}) != len(tensors)
        or any(buf[cursor:end])
        or source.seek(0, 2) != end + pos
    ):
        raise ValueError("Truncated or misaligned file")
    source.seek(end)
    return bytearray(buf[:end]), tensors


def layout(selection):
    groups = [set(range(n)) for n in rank.SIZES]
    for i, k in selection:
        if i not in range(len(groups)) or k not in groups[i]:
            raise ValueError("Missing or repeated group")
        groups[i].remove(k)
    if any(2 * len(ids) < n for ids, n in zip(groups, rank.SIZES, strict=True)):
        raise ValueError("More than half a layer removed")
    return [tuple(sorted(ids)) for ids in groups]


def runs(ids):
    result = []
    for k in ids:
        if result and result[-1][1] == k:
            result[-1] = (result[-1][0], k + 1)
        else:
            result.append((k, k + 1))
    return result


def plan(header, tensors, adapter, groups):
    if not adapter:
        p = unique(header, KEY) + 8 + len(KEY)
        if struct.unpack_from("<IIQ15I", header, p) != (9, 4, 15, *WIDTHS):
            raise ValueError("Unexpected layer widths")
        struct.pack_into("<13I", header, p + 16, *(BLOCK * len(g) for g in groups))
    edits = {}
    for i in range(13):
        if adapter:
            edits[f"blk.{i}.ffn_down.weight.lora_a"] = (i, 0, 4, 512)
        else:
            edits[f"blk.{i}.ffn_down.weight"] = (i, 0, W, 110)
            for part in ("gate", "up"):
                edits[f"blk.{i}.ffn_{part}.weight"] = (i, 1, 1, W * 110)
    operations = []
    offset = params = 0
    for t in tensors:
        struct.pack_into("<Q", header, t.offset, offset)
        dims = list(t.shape)
        count = t.size
        action = None
        if t.name in edits:
            i, axis, rows, unit = edits.pop(t.name)
            if (
                t.kind != (1 if adapter else 11)
                or dims[axis] != WIDTHS[i]
                or dims[1 - axis] != (4 if adapter else W)
                or t.size != rows * unit * rank.SIZES[i]
            ):
                raise ValueError("Wrong group packing")
            dims[axis] = len(groups[i]) * BLOCK
            struct.pack_into("<Q", header, t.dim + 8 * axis, dims[axis])
            count = rows * unit * len(groups[i])
            if count < t.size:
                action = (rows, unit, groups[i])
        if count % 32:
            raise ValueError("Misaligned cut")
        operations.append((t.size, action))
        offset += count
        params += math.prod(dims)
    if edits and not adapter:
        raise ValueError("Incomplete layer")
    if adapter and set(edits) != {
        f"blk.{i}.ffn_down.weight.lora_a" for i in (1, 4, 6, 9, 11)
    }:
        raise ValueError("Changed adapter sites")
    return operations, offset + len(header), params


def copy_tensor(stream, size, action, emit):
    if action is None:
        while size:
            block = stream.read(min(size, 2**20))
            if not block:
                raise ValueError("Incomplete tensor")
            emit(block)
            size -= len(block)
        return
    rows, unit, groups = action
    block = stream.read(size)
    if len(block) != size or size % rows:
        raise ValueError("Incomplete groups")
    spans = runs(groups)
    width = size // rows
    emit(
        b"".join(
            block[b + i * unit : b + j * unit]
            for b in range(0, size, width)
            for i, j in spans
        )
    )


def export(source, adapter, groups, destination=None):
    """A dry pass and a real export use exactly the same stream."""
    from contextlib import nullcontext

    digest = hashlib.sha256()
    with (
        source.open("rb") as inp,
        destination.open("xb") if destination else nullcontext() as out,
    ):
        header, tensors = inspect(inp, adapter)
        operations, size, params = plan(header, tensors, adapter, groups)
        written = 0

        def emit(data):
            nonlocal written
            if out and out.write(data) != len(data):
                raise ValueError("Incomplete write")
            digest.update(data)
            written += len(data)

        emit(header)
        for length, operation in operations:
            copy_tensor(inp, length, operation, emit)
        if written != size or inp.read(1):
            raise ValueError("Wrong output size")
    sha = digest.hexdigest()
    if destination:
        with destination.open("rb") as actual:
            reopened, items = inspect(actual, adapter)
        if (
            checksum(destination) != sha
            or reopened != header
            or sum(math.prod(t.shape) for t in items) != params
        ):
            raise ValueError("Reload changed the deployment")
    return sha, size, params


def build(selection, destinations=(None, None)):
    groups = layout(selection)
    files = rank.fit.parent()
    model, adapter = [
        export(p, bool(i), groups, d)
        for i, (p, d) in enumerate(zip(files, destinations, strict=True))
    ]
    return {
        "model": model[0],
        "adapter": adapter[0],
        "bytes": model[1] + adapter[1],
        "parameters": model[2] + adapter[2],
    }
