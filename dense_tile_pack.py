"""Export three matched sub-block selections from the same physical Local cut."""

import os
from contextlib import ExitStack
from pathlib import Path

import dense_recover_pack as p
import dense_tile_math as m
from binding_portable import checksum

c, f = p.c, p.f
ROOT = p.ROOT / "tile16"
DONE = ROOT / "exports.json"
BASE = p.LOCAL
TARGETS = {
    f"blk.{i}.ffn_{role}.weight": (i, role)
    for i in range(26)
    for role in ("gate", "up", "down")
}


def path(arm):
    if arm == BASE:
        return p.paths(BASE)[0]
    if arm not in m.ARMS:
        raise ValueError("Unknown layout")
    return ROOT / (arm + ".gguf")


def config():
    return {
        "driver": checksum(Path(__file__)),
        "selection": checksum(Path(m.__file__)),
        "inputs": p.setup(),
        "source": c.read(p.DONE)["digest"],
        "views": checksum(Path(f.e.__file__)),
        "bytes": p.SIZE,
        "parameters": p.PARAMS,
    }


def baseline(layers):
    return [
        [
            16 * j + h
            for j in range(f.GROUPS)
            if j not in row["scores"][BASE]["drop"]
            for h in range(16)
        ]
        for row in layers
    ]


def files(file=DONE, verify=False):
    data = c.load(file, config())
    layers = data["layers"]
    models = data["models"]
    previous = p.files()
    if (
        set(models) != {BASE, *m.ARMS}
        or len(set(models.values())) != 4
        or models[BASE] != previous["files"][BASE]["model"]
        or len(layers) != 26
    ):
        raise ValueError("Incomplete tile export")
    for k, sha in models.items():
        if path(k).stat().st_size != p.SIZE or (verify and checksum(path(k)) != sha):
            raise ValueError("Changed deployment")
    for local, layer in zip(baseline(previous["layers"]), layers, strict=True):
        if local != layer[BASE] or set(layer) != {BASE, *m.ARMS}:
            raise ValueError("Altered selection")
        counts = set()
        for arm in m.ARMS:
            plan = layer[arm]
            ids = plan["units"]
            moved = sum(i != j for i, j in zip(local, ids, strict=True))
            if (
                len(set(ids)) != m.COUNT
                or min(ids) < 0
                or max(ids) >= m.LIVE
                or len(set(ids) - set(local)) != moved
                or moved != plan["moved"]
                or not 0 <= plan["clipped"] <= moved * f.HIDDEN
            ):
                raise ValueError("Invalid movements")
            counts.add(moved)
        if len(counts) != 1:
            raise ValueError("Unmatched movement counts")
    return data


def blocks(tensor):
    if tensor.tensor_type.name != "Q3_K":
        raise ValueError("Wrong encoding")
    return tensor.data.reshape(f.HIDDEN, -1, f.PACKED)


def decode(gg, tensor):
    import numpy as np

    raw = blocks(tensor)
    w = np.empty((len(raw), raw.shape[1] * 256), dtype="f")
    for i in range(0, len(raw), 128):
        w[i : i + 128] = gg.dequantize(
            raw[i : i + 128].reshape(128, -1), tensor.tensor_type
        )
    return w


def physical(gg, src, ref, local, states, streams, offsets, layer):
    import numpy as np

    from ffn_residual import write_at

    down = f"blk.{layer}.ffn_down.weight"
    source = blocks(src[down])
    expected = blocks(ref[down])
    hosts = local[::16] // 16
    if not np.array_equal(expected, source[:, hosts]):
        raise ValueError("Wrong parent alignment")
    w = decode(gg, src[down])
    norms = np.einsum("ij,ij->j", w, w, dtype="d")
    del w
    layouts = m.plans(np.ascontiguousarray(states[:512, layer]), norms, local)
    record = {BASE: local.tolist()}
    for arm, chosen in layouts.items():
        parts = []
        clipped = 0
        moved = local != chosen
        for i in range(0, len(source), 128):
            full = m.unpack(source[i : i + 128])
            packed, n = m.relocate(full, local, chosen)
            clipped += n
            parts.append(packed)
            # Restore the vacated slots, including the original integer scales.
            v, s, d = m.unpack(packed)
            if not np.array_equal(v, full[0][:, chosen]) or not np.array_equal(
                d, full[2][:, hosts]
            ):
                raise ValueError("Damaged codes or host scales")
            v[:, moved] = full[0][:, local[moved]]
            s[:, moved] = full[1][:, local[moved]]
            if not np.array_equal(m.pack(v, s, d), expected[i : i + 128]):
                raise ValueError("Down projection rollback failed")
        write_at(streams[arm], offsets, down, np.concatenate(parts))
        for role in ("gate", "up"):
            key = f"blk.{layer}.ffn_{role}.weight"
            old = src[key].data.reshape(f.FULL, -1)
            gathered = old[m.columns(chosen)]
            write_at(streams[arm], offsets, key, gathered)
            slots = m.columns(np.flatnonzero(moved))
            gathered[slots] = old[m.columns(local[moved])]
            if not np.array_equal(gathered, ref[key].data.reshape(f.WIDTH, -1)):
                raise ValueError("Input projection rollback failed")
        record[arm] = {
            "units": chosen.tolist(),
            "clipped": clipped,
            "moved": int(moved.sum()),
        }
    return record


def verify_down(gg, old, new, local, chosen):
    """Check decoded moved and fixed values against nearest legal steps."""
    import numpy as np

    src = blocks(old)
    dest = blocks(new)
    for i in range(0, f.HIDDEN, 128):
        v, s, d = m.unpack(src[i : i + 128])
        w = gg.dequantize(dest[i : i + 128].reshape(128, -1), new.tensor_type)
        target = d[:, chosen // 16] * s[:, chosen]
        host = d[:, local // 16]
        decoded = np.divide(target, host, out=np.zeros_like(target), where=host != 0)
        step = host * np.rint(decoded).clip(-32, 31)
        selected = v[:, chosen]
        if not np.array_equal(w.reshape(selected.shape), selected * step[:, :, None]):
            raise ValueError("Misrounded decoded coefficients")
        same = chosen == local
        if not np.array_equal(step[:, same], target[:, same]):
            raise ValueError("Existing steps changed")


def reader(gg, file):
    """Release parsed vocabulary entries before opening the next large header."""
    import gc

    view = gg.GGUFReader(str(file))
    # Raw headers are still compared in full. Only this parsed field is used.
    field = "mistral3.feed_forward_length"
    view.fields = {field: view.fields[field]}
    gc.collect()
    return view


def verify_file(gg, original, file, arm, layers, source):
    import numpy as np

    restored = reader(gg, file)
    if (
        file.stat().st_size != p.SIZE
        or sum(int(z.n_elements) for z in restored.tensors) != p.PARAMS
        or bytes(restored.data[: restored.data_offset])
        != bytes(original.data[: original.data_offset])
        or restored.fields["mistral3.feed_forward_length"].contents() != f.WIDTH
    ):
        raise ValueError("Changed topology or cost")
    for t, z in zip(original.tensors, restored.tensors, strict=True):
        if (
            t.name != z.name
            or t.tensor_type != z.tensor_type
            or t.data.shape != z.data.shape
        ):
            raise ValueError("Tensor changed shape")
        if t.name not in TARGETS:
            before, after = (a.data.view("u1").reshape(-1) for a in (t, z))
            for start in range(0, len(before), 1 << 20):
                section = slice(start, start + (1 << 20))
                if not np.array_equal(before[section], after[section]):
                    raise ValueError("Unrelated tensor changed")
            continue
        i, role = TARGETS[t.name]
        src = source[t.name]
        chosen = np.asarray(layers[i][arm]["units"])
        if role == "down":
            verify_down(gg, src, z, np.asarray(layers[i][BASE]), chosen)
        elif not np.array_equal(
            src.data.reshape(f.FULL, -1)[m.columns(chosen)], z.data.reshape(f.WIDTH, -1)
        ):
            raise ValueError("Moved rows failed replay")


def build():
    import numpy as np

    import bit_tensors
    from ffn_residual import write_at

    if DONE.exists():
        return files(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    p.native.checked()
    base = p.verify(BASE)["model"]
    parent = c.verify_source()
    gg = bit_tensors.library()
    original = reader(gg, path(BASE))
    reference = reader(gg, c.BASE)
    src = {z.name: z for z in reference.tensors}
    ref = {z.name: z for z in original.tensors}
    _, states = p.measurements()
    header, offsets = p.layout(reference)
    if bytes(original.data[: original.data_offset]) != header:
        raise ValueError("Local header mismatch")
    layers = []
    tmp = {k: path(k).with_suffix(".pending") for k in m.ARMS}
    with ExitStack() as stack:
        streams = {k: stack.enter_context(v.open("wb")) for k, v in tmp.items()}

        def flush():
            for dest in streams.values():
                dest.flush()
                os.fsync(dest.fileno())
                os.posix_fadvise(dest.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

        for dest in streams.values():
            dest.write(header)
            for name, t in ref.items():
                if name not in TARGETS:
                    write_at(dest, offsets, name, np.ascontiguousarray(t.data))
        flush()
        for i, local in enumerate(baseline(p.files()["layers"])):
            layer = physical(gg, src, ref, np.array(local), states, streams, offsets, i)
            layers.append(layer)
            print("Verified movements", i, layer[m.PAIR]["moved"], flush=True)
            if i % 5 == 4:
                flush()
        flush()
    models = {BASE: base}
    for arm, file in tmp.items():
        verify_file(gg, original, file, arm, layers, src)
        models[arm] = checksum(file)
        if path(arm).exists() and checksum(path(arm)) != models[arm]:
            raise ValueError("Conflicting export")
        file.replace(path(arm))
        print("Verified reloaded file", arm, p.SIZE, flush=True)
    if (
        p.verify(BASE)["model"] != base
        or c.verify_source() != parent
        or config() != cfg
    ):
        raise ValueError("Source changed")
    c.save(
        DONE, cfg, {"layers": layers, "models": models}, lambda tmp: files(tmp, True)
    )


def job():
    from campaign import Work

    return Work(
        "tiles-export",
        DONE,
        ("./torch-run", "dense_tile_pack.py"),
        (p.DONE, p.native.SEEN),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
