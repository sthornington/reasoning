"""Keep six whole FFNs and directly slice the others in both the base and adapter."""

import struct
from pathlib import Path

import dense_fork_sort as rank
from binding_portable import checksum
from width_study import read

s, c, old = rank.s, rank.c, rank.width.pack
ROOT = rank.ROOT / "packed"
DONE = ROOT / "complete.json"
FULL, CUT, BLOCK = 8448, 5888, 256
ADAPTED = rank.width.f.SITES
BASE_PARAMS = 3245718528
BASE_BYTES = 1523447040


def paths(arm):
    if arm not in rank.ARMS:
        raise ValueError("Unknown arm")
    return ROOT / (arm + ".gguf"), ROOT / (arm + ".adapter.gguf")


def shape(layers):
    if layers and (
        sorted(set(layers)) != list(layers)
        or len(layers) != 6
        or not all(
            len(set(group).intersection(layers)) == 1 for group in rank.buckets()
        )
    ):
        raise ValueError("Unmatched placement")
    widths = [FULL if i in layers else CUT for i in range(26)]
    removed = sum(FULL - w for w in widths)
    adapter = sum(FULL - widths[i] for i in ADAPTED) * 4
    return {
        "layers": list(layers),
        "widths": widths,
        "parameters": BASE_PARAMS - removed * 3072 * 3 - adapter,
        "payload": BASE_BYTES - (removed // BLOCK) * 3072 * 3 * 110 - 2 * adapter,
    }


def keep_ids():
    layers = old.files()["layers"]
    out = []
    for layer in layers:
        gone = layer["scores"][old.LOCAL]["drop"]
        keep = [i for i in range(33) if i not in gone]
        if len(keep) != 23:
            raise ValueError("Wrong surviving channels")
        out.append(keep)
    return out


def config():
    return {
        "script": checksum(Path(__file__)),
        "ranking": read(rank.RESULT)["digest"],
        "base": s.files(s.WIDE)[1],
        "slices": read(old.DONE)["digest"],
        "small": s.files(s.LOCAL)[1]["model"],
        "sites": list(ADAPTED),
    }


def section(t):
    bits = t.name.split(".")
    if (
        len(bits) > 3
        and bits[0] == "blk"
        and bits[2] in ("ffn_gate", "ffn_up", "ffn_down")
    ):
        return int(bits[1])
    return None


def resized(reader, widths, adapter):
    header = bytearray(reader.data[: reader.data_offset])
    sizes = {}
    cursor = 0
    active = set()
    for t in reader.tensors:
        field = t.field
        p = field.offset + sum(a.nbytes for a in field.parts[:4])
        if struct.unpack_from("<IQ", header, p) != (
            int(t.tensor_type),
            t.data_offset - reader.data_offset,
        ):
            raise ValueError("Stale tensor directory")
        j = section(t)
        size = t.n_bytes
        if j is not None:
            active.add(j)
            dims = list(map(int, t.shape))
            if adapter:
                if t.tensor_type.name != "F16" or j not in ADAPTED:
                    raise ValueError("Unexpected adapter")
                if t.name.endswith("lora_a") and dims == [FULL, 4]:
                    dims[0] = widths[j]
                    size = 2 * widths[j] * 4
                elif not (t.name.endswith("lora_b") and dims == [4, 3072]):
                    raise ValueError("Wrong factor")
            else:
                col = 0 if ".ffn_down." in t.name else 1
                if (
                    t.tensor_type.name != "Q3_K"
                    or dims[col] != FULL
                    or dims[1 - col] != 3072
                ):
                    raise ValueError("Different base")
                size = (widths[j] // BLOCK) * 110 * 3072
                dims[col] = widths[j]
            offset = p - 8 * len(dims)
            if tuple(t.shape) != struct.unpack_from(
                "<" + "Q" * len(dims), header, offset
            ):
                raise ValueError("Unexpected shape encoding")
            struct.pack_into("<" + "Q" * len(dims), header, offset, *dims)
        if size % reader.alignment:
            raise ValueError("Unaligned payload")
        struct.pack_into("<Q", header, p + 4, cursor)
        sizes[t.name] = size
        cursor += size
    if active != set(ADAPTED if adapter else range(26)):
        raise ValueError("Incomplete feed-forward layout")
    if not adapter:
        key = reader.fields["mistral3.feed_forward_length"]
        pos = key.offset + sum(x.nbytes for x in key.parts[: key.data[0]])
        if struct.unpack_from("<II", header, pos - 4) != (4, FULL):
            raise ValueError("Nonuniform parent")
        if len(set(widths)) == 1:
            struct.pack_into("<I", header, pos, widths[0])
        else:
            last = reader.tensors[-1].field
            end = last.offset + sum(a.nbytes for a in last.parts)
            if not 0 <= len(header) - end < reader.alignment or any(header[end:]):
                raise ValueError("Changed GGUF padding")
            del header[end:]
            header[pos - 4 : pos + 4] = struct.pack("<IIQ26I", 9, 4, 26, *widths)
            header.extend(bytes(-len(header) % reader.alignment))
    elif reader.fields["adapter.lora.alpha"].contents() != 8:
        raise ValueError("Changed gain")
    return header, sizes


def write_one(gg, reader, widths, keeps, dest, adapter):
    import numpy as np

    header, sizes = resized(reader, widths, adapter)
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as out:
        out.write(header)
        for t in reader.tensors:
            j = section(t)
            x = t.data
            if j is not None and widths[j] == CUT:
                if adapter:
                    if t.name.endswith("lora_a"):
                        x = x.reshape(4, 33, BLOCK)[:, keeps[j], :]
                else:
                    x = old.packed(t, 33)[keeps[j]]
                    if ".ffn_down." in t.name:
                        x = x.transpose(1, 0, 2)
            if (
                x.nbytes != sizes[t.name]
                or out.write(memoryview(np.ascontiguousarray(x)).cast("B")) != x.nbytes
            ):
                raise ValueError("Payload incomplete")
    after = gg.GGUFReader(str(tmp))
    if bytes(after.data[: after.data_offset]) != header:
        raise ValueError("Header mismatch")
    if not adapter:
        actual = after.fields["mistral3.feed_forward_length"].contents()
        if ([actual] * 26 if isinstance(actual, int) else list(actual)) != widths:
            raise ValueError("Wrong per-layer metadata")
    for src, dst in zip(reader.tensors, after.tensors, strict=True):
        if src.name != dst.name or src.tensor_type != dst.tensor_type:
            raise ValueError("Changed encoding")
        j = section(src)
        if j is None or widths[j] == FULL or src.name.endswith("lora_b"):
            if not np.array_equal(src.data, dst.data):
                raise ValueError("Unexpected tensor change")
        elif adapter:
            indices = [i * BLOCK + h for i in keeps[j] for h in range(BLOCK)]
            if not np.array_equal(
                src.data.reshape(4, FULL)[:, indices], dst.data.reshape(4, CUT)
            ):
                raise ValueError("Wrong factor coordinates")
        else:
            a, b = old.packed(src, 33), old.packed(dst, 23)
            if any(
                not np.array_equal(a[i], v) for i, v in zip(keeps[j], b, strict=True)
            ):
                raise ValueError("Packed groups changed")
    extra = after.data_offset - reader.data_offset
    sha = checksum(tmp)
    if dest.exists() and checksum(dest) != sha:
        raise ValueError("Refusing to replace a different export")
    tmp.replace(dest)
    return sha, sum(int(t.n_elements) for t in after.tensors), extra


def export(gg, parents, keeps, layers, files):
    spec = shape(layers)
    model, adapter = [
        write_one(gg, src, spec["widths"], keeps, path, bool(j))
        for j, (src, path) in enumerate(zip(parents, files, strict=True))
    ]
    size = sum(path.stat().st_size for path in files)
    if (
        model[1] + adapter[1] != spec["parameters"]
        or size != spec["payload"] + model[2]
        or adapter[2]
        or (not layers and model[0] != s.files(s.LOCAL)[1]["model"])
    ):
        raise ValueError("Unmatched deployment")
    return {**spec, "bytes": size, "model": model[0], "adapter": adapter[0]}


def checked(file=DONE):
    plans = rank.checked()["plans"]
    data = c.load(file, config())
    if set(data) != set(rank.ARMS) or len({data[k]["bytes"] for k in rank.MIXED}) != 1:
        raise ValueError("Different file budgets")
    for arm, rec in data.items():
        spec = shape(plans[arm])
        if (
            any(rec[k] != v for k, v in spec.items())
            or not 0 <= rec["bytes"] - spec["payload"] <= 160
            or sum(p.stat().st_size for p in paths(arm)) != rec["bytes"]
        ):
            raise ValueError("Changed size or plan")
    return data


def verify(arm):
    info = checked()[arm]
    if [checksum(x) for x in paths(arm)] != [info["model"], info["adapter"]]:
        raise ValueError("Deployment changed")
    return info


def build():
    import bit_tensors

    if DONE.exists():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    gg = bit_tensors.library()
    cfg = config()
    plans = rank.checked()["plans"]
    parents = [gg.GGUFReader(str(x)) for x in s.verify(s.WIDE)]
    keeps = keep_ids()
    results = {}
    for arm in (rank.SLICED, *rank.MIXED):
        results[arm] = export(gg, parents, keeps, plans[arm], paths(arm))
        print("Verified", arm, results[arm]["bytes"], flush=True)
    s.verify(s.WIDE)
    c.save(DONE, cfg, results, checked)


def job():
    from campaign import Work

    return Work(
        "fork-sort-export",
        DONE,
        ("./run-block-cut", "--fork-sort"),
        (rank.RESULT, old.DONE),
    )


if __name__ == "__main__":
    build()
