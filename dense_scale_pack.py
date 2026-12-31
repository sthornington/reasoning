"""Export 23 narrower feed-forward blocks and independently audit each Q3_K block."""

import struct
from pathlib import Path

import dense_scale_fit as f
from binding_portable import checksum
from width_study import read

a, j, c, r, h = f.a, f.j, f.c, f.r, f.steps.h
SCRIPT = Path(__file__)
ROOT = f.ROOT / "deploy"
READY = ROOT / "files.json"
ADAPTERS = ("padded", "pair")
ARMS = tuple(k + suffix for suffix in ("", "-pair") for k in f.MODES)
WIDTHS = [(f.KEEP if k in f.LAYERS else f.GROUPS) * f.BLOCK for k in range(26)]
HIDDEN = f.BLOCK * f.GROUPS
DROPPED = len(f.LAYERS) * (f.GROUPS - f.KEEP)
ADAPTER_DROP = 14 * (f.GROUPS - f.KEEP) * f.BLOCK * 4
PARAMETERS = 2975422208 - DROPPED * f.BLOCK * f.W * 3 - ADAPTER_DROP
PAYLOAD_DROP = DROPPED * f.SIZE * f.W * 3 + 2 * ADAPTER_DROP
META = "mistral3.feed_forward_length"


def config():
    return {
        "writer": checksum(SCRIPT),
        "fit": read(f.READY)["digest"],
        "source": read(a.READY)["digest"],
        "protected": read(h.READY)["digest"],
        "widths": WIDTHS,
    }


def original(m):
    if m not in ADAPTERS:
        raise ValueError("Unknown intervention")
    return a.deployment("padded") if m == "padded" else h.deployment("guard-quarter")


def files(m):
    if m not in ARMS:
        raise ValueError("Unknown cut")
    base = m.split("-")[0]
    tag = "pair" if m.endswith("-pair") else "padded"
    return ROOT / (base + ".gguf"), ROOT / (tag + ".lora.gguf")


def site(name):
    parts = name.split(".")
    if (
        len(parts) >= 4
        and parts[0] == "blk"
        and parts[2] in ("ffn_gate", "ffn_up", "ffn_down")
    ):
        return int(parts[1])
    return None


def directory(reader):
    buf = bytearray(reader.data[: reader.data_offset])
    sizes = {}
    cursor = 0
    seen = set()
    for tensor in reader.tensors:
        field = tensor.field
        p = field.offset + sum(x.nbytes for x in field.parts[:4])
        if struct.unpack_from("<IQ", buf, p) != (
            int(tensor.tensor_type),
            tensor.data_offset - reader.data_offset,
        ):
            raise ValueError("Invalid base layout")
        k = site(tensor.name)
        size = tensor.n_bytes
        if k is not None:
            seen.add(tensor.name)
            i = int(".ffn_down." not in tensor.name)
            dims = list(map(int, tensor.shape))
            pos = p - len(dims) * 8
            if (
                dims[i] != HIDDEN
                or dims[1 - i] != f.W
                or tensor.tensor_type.name != "Q3_K"
                or dims[2:] != [1, 1]
                or tuple(dims) != struct.unpack_from("<4Q", buf, pos)
            ):
                raise ValueError("Wrong quantized layer")
            struct.pack_into("<Q", buf, pos + i * 8, WIDTHS[k])
            size = WIDTHS[k] // f.BLOCK * f.SIZE * f.W
        if size % reader.alignment:
            raise ValueError("Expected aligned tensor")
        struct.pack_into("<Q", buf, p + 4, cursor)
        cursor += size
        sizes[tensor.name] = size
    if seen != {
        f"blk.{k}.ffn_{m}.weight" for k in range(26) for m in ("gate", "up", "down")
    }:
        raise ValueError("Missing projections")
    key = reader.fields[META]
    p = key.offset + sum(x.nbytes for x in key.parts[: key.data[0]])
    if struct.unpack_from("<II", buf, p - 4) != (4, HIDDEN):
        raise ValueError("Expected uniform parent")
    last = reader.tensors[-1].field
    end = last.offset + sum(x.nbytes for x in last.parts)
    if not 0 <= len(buf) - end < reader.alignment or any(buf[end:]):
        raise ValueError("Directory padding")
    del buf[end:]
    buf[p - 4 : p + 4] = struct.pack("<IIQ26I", 9, 4, 26, *WIDTHS)
    buf.extend(bytes(-len(buf) % reader.alignment))
    return buf, sizes


def subset(tensor, k, keep, mode):
    import numpy as np

    if ".ffn_down." not in tensor.name:
        return tensor.data.reshape(f.GROUPS, f.BLOCK, -1)[keep]
    blocks = tensor.data.reshape(f.W, f.GROUPS, f.SIZE)[:, keep].copy(order="C")
    if mode != "cut":
        ratio = f.get_delta(k)
        if mode == "rotate":
            ratio = np.roll(ratio, f.rotate(k), axis=0)
        scales = f.corrected(f.scale_data(tensor)[:, keep], ratio)
        blocks[:, :, 108:] = (
            np.ascontiguousarray(scales).view("u1").reshape(f.W, f.KEEP, 2)
        )
    return blocks


def audit(old, new, rows, mode):
    import numpy as np

    if old.name != new.name or old.tensor_type != new.tensor_type:
        raise ValueError("Changed tensor type")
    k = site(old.name)
    if k not in f.LAYERS:
        if tuple(old.shape) != tuple(new.shape) or not np.array_equal(
            old.data.view("u1"), new.data.view("u1")
        ):
            raise ValueError("Untouched tensor changed")
        return 0
    keep = rows[k]["keep"]
    if ".ffn_down." not in old.name:
        if tuple(new.shape[:2]) != (f.W, WIDTHS[k]):
            raise ValueError("Wrong input projection")
        src = old.data.reshape(HIDDEN, -1)
        columns = np.concatenate(
            [np.arange(i * f.BLOCK, (i + 1) * f.BLOCK) for i in keep]
        )
        if not np.array_equal(src[columns], new.data.reshape(WIDTHS[k], -1)):
            raise ValueError("Altered gate or up")
        return 0
    if tuple(new.shape[:2]) != (WIDTHS[k], f.W):
        raise ValueError("Wrong output projection")
    src = old.data.reshape(f.W, f.GROUPS, f.SIZE)
    dst = new.data.reshape(f.W, f.KEEP, f.SIZE)
    if not np.array_equal(src[:, keep, :108], dst[:, :, :108]):
        raise ValueError("Altered quantized coefficients")
    old_scales = src[:, keep, 108:].copy().view("<f2").reshape(f.W, -1)
    new_scales = dst[:, :, 108:].copy().view("<f2").reshape(f.W, -1)
    if mode == "cut":
        expected = old_scales
    else:
        ratio = f.get_delta(k)
        if mode == "rotate":
            ratio = ratio[(np.arange(f.W) - f.rotate(k)) % f.W]
        expected = (old_scales.astype(float) * (1 + ratio)).astype("<f2")
    if not np.array_equal(expected.view("<u2"), new_scales.view("<u2")):
        raise ValueError("Wrong output scales")
    return int(np.count_nonzero(new_scales != old_scales))


def base(gg, reader, rows, m):
    import numpy as np

    path = files(m)[0]
    tmp = path.with_suffix(".partial")
    header, sizes = directory(reader)
    with tmp.open("wb") as stream:
        stream.write(header)
        for tensor in reader.tensors:
            k = site(tensor.name)
            data = (
                tensor.data
                if k not in f.LAYERS
                else subset(tensor, k, rows[k]["keep"], m)
            )
            if (
                data.nbytes != sizes[tensor.name]
                or stream.write(memoryview(np.ascontiguousarray(data)).cast("B"))
                != data.nbytes
            ):
                raise ValueError("Incomplete physical cut")
    out = gg.GGUFReader(str(tmp))
    if (
        out.fields[META].contents() != WIDTHS
        or bytes(out.data[: out.data_offset]) != header
        or tmp.stat().st_size != len(header) + sum(sizes.values())
    ):
        raise ValueError("Invalid directory")
    changed = sum(
        audit(old, new, rows, m)
        for old, new in zip(reader.tensors, out.tensors, strict=True)
    )
    if (m == "cut") != (changed == 0):
        raise ValueError("No treatment difference")
    sha = checksum(tmp)
    if path.exists() and checksum(path) != sha:
        raise ValueError("Existing compact export differs")
    tmp.replace(path)
    return sha, sum(int(x.n_elements) for x in out.tensors), changed


def restrict(weights, rows):
    import numpy as np

    out = {}
    dropped = 0
    for name, x in weights.items():
        k = site(name)
        if k in f.LAYERS and name.endswith(a.A):
            if x.shape != (4, HIDDEN) or ".ffn_down." not in name:
                raise ValueError("Unknown adapter")
            keep = rows[k]["keep"]
            y = (
                x.reshape(4, f.GROUPS, f.BLOCK)[:, keep, :]
                .reshape(4, -1)
                .copy(order="C")
            )
            expected = np.concatenate(
                [x[:, i * f.BLOCK : (i + 1) * f.BLOCK] for i in keep], axis=1
            )
            if not np.array_equal(y, expected):
                raise ValueError("Adapter columns changed")
            dropped += x.size - y.size
            out[name] = y
        else:
            out[name] = x.copy()
    if dropped != ADAPTER_DROP:
        raise ValueError("Wrong adapter savings")
    return out


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    refs = doc["refs"]
    if (
        set(refs) != set(ARMS)
        or len({v["model"] for v in refs.values()}) != 3
        or len({v["adapter"] for v in refs.values()}) != 2
        or len({v["bytes"] for v in refs.values()}) != 1
    ):
        raise ValueError("Unmatched costs or controls")
    prior = original("pair")[1]
    hashes = {}
    for m, info in refs.items():
        paths = files(m)
        if (
            info["parameters"] != PARAMETERS
            or info["bytes"] != sum(t.stat().st_size for t in paths)
            or info["bytes"] + PAYLOAD_DROP - prior["bytes"] not in (96, 128)
        ):
            raise ValueError("Unexpected file size")
        if verify:
            for key, path in zip(("model", "adapter"), paths, strict=True):
                if path not in hashes:
                    hashes[path] = checksum(path)
                if hashes[path] != info[key]:
                    raise ValueError("Changed deployment")
    return doc


def deployment(m):
    if m in (c.BASE, c.RESET):
        return r.deployment(c.BASE)
    return c.W, checked()["refs"][m], files(m)


def run():
    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    rows = f.checked()
    gg = bit_tensors.library()
    adapters = {}
    src = None
    for m in ADAPTERS:
        _, ref, paths = original(m)
        r.t.a.verify(ref, paths)
        if src is not None and src != paths[0]:
            raise ValueError("Different original base")
        src = paths[0]
        rd = gg.GGUFReader(str(paths[1]))
        if rd.fields["adapter.lora.alpha"].contents() != a.ALPHA:
            raise ValueError("Wrong adapter scale")
        out = restrict({t.name: t.data for t in rd.tensors}, rows)
        path = ROOT / (m + ".lora.gguf")
        a.write(gg, path, out)
        adapters[m] = (checksum(path), sum(v.size for v in out.values()))
    reader = gg.GGUFReader(str(src))
    bases = {m: base(gg, reader, rows, m) for m in f.MODES}
    refs = {}
    for m in ARMS:
        model, n, _ = bases[m.split("-")[0]]
        adapter, extra = adapters["pair" if m.endswith("-pair") else "padded"]
        refs[m] = {
            "parameters": n + extra,
            "bytes": sum(t.stat().st_size for t in files(m)),
            "model": model,
            "adapter": adapter,
        }
    for m in ADAPTERS:
        r.t.a.verify(*original(m)[1:])
    data = {"refs": refs, "changed": {m: v[2] for m, v in bases.items()}}
    j.c.save(READY, cfg, data, lambda file: checked(file, True))
    print(
        "Verified six compact deployments",
        PARAMETERS,
        refs["fit"]["bytes"],
        data["changed"],
        flush=True,
    )


def job():
    from campaign import Work

    return Work(
        "scale-exports",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--scale-pack"),
        (f.READY, a.READY, h.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
