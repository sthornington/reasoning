"""Write and check a single group of Q3 columns and optional Q4 rows in place on a copy."""

import shutil

import rule_switch as r
from binding_portable import checksum

t = r.cp.t
LAYER = 25
BLOCK = 256
K = 24
WIDTH = 6144


def spans(block, ids, width=WIDTH):
    if (
        type(block) != int
        or block not in range(width // BLOCK)
        or len(ids) != K
        or ids != sorted(set(ids))
        or any(type(i) != int or i // BLOCK != block for i in ids)
    ):
        raise ValueError("Invalid channel layout")
    return slice(BLOCK * block, BLOCK * (block + 1))


def values(book):
    entries = {v.name: v for v in book.tensors}
    layers = [entries[name] for name in t.b.f.o.names(LAYER)]
    if [int(v.tensor_type) for v in layers] != [12, 12, 11]:
        raise ValueError("Unexpected projection types")
    return layers


def pack(gg, source, path, block, ids, weights, cfg, *, base_path=None, width=WIDTH):
    import numpy as np

    from ffn_residual import pack as quantize

    span = spans(block, ids, width)
    hidden = t.b.f.HIDDEN
    gate, up, down = values(source)

    def encoded(mat, kind):
        return quantize(mat.detach().float().cpu().contiguous().numpy(), kind=kind)

    patches = []
    for mat, tensor in zip(weights[:2], (gate, up), strict=True):
        if mat is None:
            continue
        if tuple(mat.shape) != (K, hidden):
            raise ValueError("Bad replacement rows")
        data = encoded(mat, 12)
        stride = hidden // BLOCK * 144
        for j, i in enumerate(ids):
            patches.append((tensor.data_offset + i * stride, data[j]))
    if tuple(weights[2].shape) != (hidden, BLOCK):
        raise ValueError("Bad replacement columns")
    cols = encoded(weights[2], 11)
    stride = width // BLOCK * t.b.f.BLOCK_BYTES
    for i, row in enumerate(cols):
        patches.append(
            (
                down.data_offset
                + i * stride
                + (span.start // BLOCK) * t.b.f.BLOCK_BYTES,
                row,
            )
        )
    temp = path.with_suffix(".partial")
    shutil.copyfile(t.path(r.BASE) if base_path is None else base_path, temp)
    with temp.open("r+b") as out:
        for start, chunk in patches:
            out.seek(start)
            out.write(chunk.tobytes())
    saved = gg.GGUFReader(str(temp))
    if (
        temp.stat().st_size != cfg["bytes"]
        or len(source.tensors) != len(saved.tensors)
        or sum(int(v.n_elements) for v in saved.tensors) != cfg["parameters"]
    ):
        raise ValueError("Changed deployment size")
    last = 0
    for begin, buf in sorted(patches, key=lambda p: p[0]):
        stop = begin + buf.nbytes
        if (
            begin < last
            or not np.array_equal(source.data[last:begin], saved.data[last:begin])
            or not np.array_equal(saved.data[begin:stop], buf.ravel())
        ):
            raise ValueError("Altered unrelated byte or incorrect quantization")
        last = stop
    if not np.array_equal(source.data[last:], saved.data[last:]):
        raise ValueError("Unexpected tail")
    for old, new in zip(values(source), values(saved), strict=True):
        if old.data_offset != new.data_offset or old.data.shape != new.data.shape:
            raise ValueError("Different row layout")
    sha = checksum(temp)
    if path.exists() and checksum(path) != sha:
        raise ValueError("Different earlier edit")
    temp.replace(path)
    return sha
