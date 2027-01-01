"""Remove eight Q3_K groups and fold the response predictor into a down adapter."""

import math
import struct
from pathlib import Path

import dense_three_group_repair as repair
from binding_portable import checksum
from width_study import read

screen, local = repair.screen, repair.screen.local
w = screen.w
SCRIPT = Path(__file__)
ROOT = repair.ROOT / "packed"
MODEL, READY = ROOT / "narrow.gguf", ROOT / "files.json"
W, H, G, DROP = local.W, local.H, screen.GROUP, 8
WIDTH = H - DROP * G
BASE, RESET = "original", "restore"
BARE, PAD = "bare", "padded"
EDITS = {
    BARE: (None, 0),
    PAD: (None, 128),
    "plain128": ("plain", 128),
    "paired128": ("paired", 128),
    "shuffle128": ("shuffle", 128),
    "paired32": ("paired", 32),
}
ORDER = (BASE, *EDITS, RESET)
KEY = "mistral3.feed_forward_length"
AXIS = {w.G: 1, w.U: 1, w.D: 0}


def parent():
    return local.cut.MODEL, local.prior.tx.fit.path(local.prior.BASE)


def side(a):
    if a not in EDITS:
        raise ValueError("Unknown width edit")
    return ROOT / f"{a}.lora.gguf"


def head(a):
    if a not in ORDER:
        raise ValueError("Unknown deployment")
    return ROOT / "compact.head" if a in EDITS else local.head(local.FULL)


def config():
    return {
        "driver": checksum(SCRIPT),
        "writer": checksum(Path(w.pair.__file__)),
        "inputs": [
            read(p)["digest"] for p in (screen.READY, repair.READY, local.READY)
        ],
        "parent": local.config()["parents"][0],
        "head": checksum(head(BASE)),
        "width": WIDTH,
        "selection": screen.checked()["plans"][str(DROP)]["joint"][0],
    }


def layout(removed):
    if (
        len(set(removed)) != DROP
        or len(removed) != DROP
        or any(i not in range(H // G) for i in removed)
    ):
        raise ValueError("Bad removal")
    groups = [i for i in range(H // G) if i not in removed]
    return groups, [i * G + j for i in groups for j in range(G)]


def remap(raw, columns):
    ids = struct.unpack_from("<4i", raw)
    if sorted(set(ids)) != list(ids) or any(i not in columns for i in ids):
        raise ValueError("A comparison channel was lost")
    return struct.pack("<4i", *(columns.index(i) for i in ids)) + raw[16:]


def directory(reader):
    header = bytearray(reader.data[: reader.data_offset])
    field = reader.fields[KEY]
    widths = list(map(int, field.contents()))
    start = field.offset + sum(a.nbytes for a in field.parts[:2])
    if (
        len(widths) != 15
        or widths[13] != H
        or struct.unpack_from("<IIQ15I", header, start) != (9, 4, 15, *widths)
    ):
        raise ValueError("Wrong parent layout")
    widths[13] = WIDTH
    struct.pack_into("<IIQ15I", header, start, 9, 4, 15, *widths)
    offset = 0
    seen = set()
    for t in reader.tensors:
        f = t.field
        cursor = f.offset + sum(a.nbytes for a in f.parts[:4])
        if struct.unpack_from("<IQ", header, cursor) != (
            int(t.tensor_type),
            t.data_offset - reader.data_offset,
        ):
            raise ValueError("Changed directory")
        struct.pack_into("<Q", header, cursor + 4, offset)
        size = int(t.n_bytes)
        if t.name in AXIS:
            axis = AXIS[t.name]
            dims = list(map(int, t.shape))
            if (
                dims[axis] != H
                or dims[1 - axis] != W
                or dims[2:] != [1, 1]
                or t.tensor_type.name != "Q3_K"
                or size != H // G * W * 110
                or struct.unpack_from("<4Q", header, cursor - 32) != tuple(dims)
            ):
                raise ValueError("Wrong quantized shape")
            struct.pack_into("<Q", header, cursor - 32 + 8 * axis, WIDTH)
            size = WIDTH // G * W * 110
            seen.add(t.name)
        if size % reader.alignment:
            raise ValueError("Unexpected alignment")
        offset += size
    if seen != set(AXIS):
        raise ValueError("Missing feed-forward tensor")
    return header, widths, offset + len(header)


def select(t, groups, columns):
    import numpy as np

    if t.name not in AXIS:
        return t.data
    if t.name == w.D:
        return np.ascontiguousarray(t.data.reshape(W, H // G, 110)[:, groups])
    return np.ascontiguousarray(t.data.reshape(H, -1)[columns])


def pack(gg, model, groups, columns):
    import numpy as np

    header, widths, size = directory(model)
    tmp = MODEL.with_suffix(".writing")
    file = MODEL if MODEL.exists() else tmp
    if file == tmp:
        with tmp.open("wb") as stream:
            stream.write(header)
            for t in model.tensors:
                stream.write(memoryview(select(t, groups, columns)).cast("B"))
    packed = gg.GGUFReader(str(file))
    if (
        file.stat().st_size != size
        or bytes(packed.data[: packed.data_offset]) != header
        or list(packed.fields[KEY].contents()) != widths
    ):
        raise ValueError("Invalid compact file")
    params = 0
    for t, after in zip(model.tensors, packed.tensors, strict=True):
        if (
            t.name != after.name
            or t.tensor_type != after.tensor_type
            or not np.array_equal(
                select(t, groups, columns).reshape(-1), after.data.reshape(-1)
            )
        ):
            raise ValueError("Changed retained weights")
        params += int(after.n_elements)
    if file == tmp:
        tmp.replace(MODEL)
    return packed, params


def fold(down, old_a, old_b, factors):
    """Absorb y @ L @ R into the same adapter that makes retained output y."""
    import numpy as np

    left, right = factors
    d, c = down.shape
    rank, extra = old_a.shape[0], left.shape[0]
    if (
        old_a.shape != (rank, c)
        or old_b.shape != (d, rank)
        or left.shape != (extra, d)
        or right.shape != left.shape
        or not rank
        or not 0 <= extra <= min(d, c)
    ):
        raise ValueError("Mismatched ranks")
    old = old_b.astype(float) @ old_a.astype(float) * (2 / rank)
    projection = left.astype(float) @ (down + old)
    total = rank + extra
    scale = math.sqrt(total / 2)
    a = np.vstack([old_a, projection * scale]).astype("<f2")
    b = np.column_stack(
        [old_b.astype(float) * (total / rank), right.T.astype(float) * scale]
    ).astype("<f2")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite down adapter")
    expected = right.T.astype(float) @ projection
    diff = (2 / total) * (b.astype(float) @ a.astype(float)) - old - expected
    error = float(np.linalg.norm(diff) / max(1e-12, np.linalg.norm(old + expected)))
    if not 0 <= error < 0.002:
        raise ValueError("Excessive rounding in adapter")
    return a, b, error


def export(gg, packed, adapter, columns, count):
    import numpy as np

    if float(adapter.fields["adapter.lora.alpha"].contents()) != 2:
        raise ValueError("Wrong adapter multiplier")
    old = {t.name: t.data.copy() for t in adapter.tensors}
    for name in (w.G, w.U):
        old[name + w.B] = old[name + w.B][columns]
    old[w.D + w.A] = old[w.D + w.A][:, columns].copy()
    t = next(v for v in packed.tensors if v.name == w.D)
    down = gg.quants.dequantize(t.data.reshape(W, -1), t.tensor_type).astype(float)
    if down.shape != (W, WIDTH):
        raise ValueError("Bad down projection")
    sha = checksum(MODEL)
    files, drift = {}, {}
    for key, (arm, rank) in EDITS.items():
        if arm is None:
            factors = np.zeros((2, rank, W), dtype="<f2")
        else:
            factors = np.fromfile(repair.path(DROP, arm, rank), dtype="<f2").reshape(
                2, rank, W
            )
        mats = old.copy()
        mats[w.D + w.A], mats[w.D + w.B], drift[key] = fold(
            down, old[w.D + w.A], old[w.D + w.B], factors
        )
        w.pair.write(gg, side(key), mats)
        files[key] = {
            "model": sha,
            "adapter": checksum(side(key)),
            "parameters": count + sum(a.size for a in mats.values()),
            "bytes": MODEL.stat().st_size + side(key).stat().st_size,
        }
        print(
            "Verified",
            key,
            files[key]["parameters"],
            files[key]["bytes"],
            drift[key],
            flush=True,
        )
    return files, drift


def checked(file=READY):
    cfg = config()
    doc = local.STORE.load(file, cfg)
    _, cols = layout(cfg["selection"])
    original = cfg["parent"]
    if (
        set(doc["files"]) != set(ORDER[:-1])
        or set(doc["drift"]) != set(EDITS)
        or doc["files"][BASE] != original
        or doc["heads"] != [cfg["head"], checksum(head(BARE))]
        or head(BARE).read_bytes() != remap(head(BASE).read_bytes(), cols)
        or len({d["adapter"] for d in doc["files"].values()}) != len(ORDER) - 1
        or len({doc["files"][k]["model"] for k in EDITS}) != 1
    ):
        raise ValueError("Changed compact artifacts")
    for name, (_, rank) in EDITS.items():
        ref = doc["files"][name]
        saved = DROP * G * (3 * W + 16) - rank * (W + WIDTH)
        if (
            ref["parameters"] != original["parameters"] - saved
            or not 0 < ref["bytes"] < original["bytes"]
            or ref["bytes"] != MODEL.stat().st_size + side(name).stat().st_size
            or ref["adapter"] != checksum(side(name))
            or not 0 <= doc["drift"][name] < 0.002
        ):
            raise ValueError("Invalid deployed size or correction")
    return doc


def deployment(a):
    if a not in ORDER:
        raise ValueError("Unknown edit")
    n, parent_ref, inputs, v = local.deployment(local.FULL)
    if a not in EDITS:
        return n, parent_ref, inputs, v
    return n, checked()["files"][a], (MODEL, side(a)), v


def run():
    import bit_tensors

    if READY.exists():
        doc = checked()
        if checksum(MODEL) != doc["files"][BARE]["model"]:
            raise ValueError("Deployment changed")
        return
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    local.checked()
    repair.checked()
    verify = local.cut.depth.tr.r.t.a.verify
    verify(cfg["parent"], parent())
    groups, columns = layout(cfg["selection"])
    head(BARE).write_bytes(remap(head(BASE).read_bytes(), columns))
    gg = bit_tensors.library()
    model, adapter = [gg.GGUFReader(str(p)) for p in parent()]
    packed, params = pack(gg, model, groups, columns)
    files, drift = export(gg, packed, adapter, columns, params)
    verify(cfg["parent"], parent())
    verify(files[BARE], (MODEL, side(BARE)))
    repair.checked()
    doc = {
        "files": {BASE: cfg["parent"], **files},
        "drift": drift,
        "heads": [checksum(head(BASE)), checksum(head(BARE))],
    }
    local.STORE.save(READY, cfg, doc, checked)


def job():
    from campaign import Work

    return Work(
        "narrow-export",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--narrow-export"),
        (repair.READY, local.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
