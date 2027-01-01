"""Remove the four full blocks between a frozen comparison and its delivery."""

import struct
from pathlib import Path

import dense_three_boundary_gain as gain
import dense_three_depth as depth
import dense_three_transport as parent
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
fit = parent.fit
ROOT = fit.ROOT / "readout"
READY = ROOT / "files.json"
MODEL, ADAPTER = ROOT / "direct.gguf", ROOT / "direct.lora.gguf"
DROP = (14, 15, 16, 17)
FULL, FAR, NEAR, CUT, CUT_FAR, RESET = (
    "thought",
    "fourfold",
    "quarter",
    "short",
    "short-fourfold",
    "restore",
)
SCALES = {FAR: 4.0, NEAR: 0.25}
SHORT = (CUT, CUT_FAR)
ORDER = (FULL, FAR, NEAR, *SHORT, RESET)
packing = depth.packing


def head(arm):
    if arm not in ORDER:
        raise ValueError("Unknown delivery comparison")
    if arm == CUT_FAR:
        arm = FAR
    return ROOT / (arm + ".head") if arm in SCALES else gain.prior.HEAD


def config():
    return {
        "script": checksum(SCRIPT),
        "source": checksum(Path(packing.__file__)),
        "base": fit.deployment(fit.LONG)[1],
        "gain": gain.prior.spec(fit.BASE)["head"],
        "frozen": read(fit.READY)["digest"],
        "scales": SCALES,
        "removed": list(DROP),
    }


def layout(rd):
    """Preserve all original tensor bytes, including the last block's command features."""
    header = bytearray(rd.data[: rd.tensors[0].field.offset])
    if (
        rd.alignment != 32
        or struct.unpack_from("<4sIQ", header) != (b"GGUF", 3, 173)
        or len(rd.tensors) != 173
    ):
        raise ValueError("Unexpected directory")
    layers = rd.fields["mistral3.block_count"]
    p = layers.offset + sum(x.nbytes for x in layers.parts[: layers.data[0]])
    if struct.unpack_from("<II", header, p - 4) != (4, 19):
        raise ValueError("Unexpected depth")
    struct.pack_into("<I", header, p, 15)
    width = rd.fields[depth.WIDTH]
    widths = list(map(int, width.contents()))
    kept_widths = [v for i, v in enumerate(widths) if i not in DROP]
    old = struct.pack("<IIQ19I", 9, 4, 19, *widths)
    pos = width.offset + sum(x.nbytes for x in width.parts[:2])
    if header[pos : pos + len(old)] != old:
        raise ValueError("Bad feed-forward widths")
    header[pos : pos + len(old)] = struct.pack("<IIQ15I", 9, 4, 15, *kept_widths)
    tensors = {}
    offset = 0
    for x in rd.tensors:
        name = packing.renumber(x.name, DROP)
        if name is None:
            continue
        a = x.field.offset
        record = bytes(rd.data[a : a + sum(v.nbytes for v in x.field.parts)])
        orig, new = x.name.encode(), name.encode()
        if (
            name in tensors
            or x.n_bytes % rd.alignment
            or not record.startswith(struct.pack("<Q", len(orig)) + orig)
            or struct.unpack_from("<IQ", record, len(record) - 12)
            != (int(x.tensor_type), x.data_offset - rd.data_offset)
        ):
            raise ValueError("Changed tensor offsets")
        header.extend(
            struct.pack("<Q", len(new))
            + new
            + record[8 + len(orig) : -8]
            + struct.pack("<Q", offset)
        )
        tensors[name] = x
        offset += int(x.n_bytes)
    if (
        len(tensors) != 137
        or tensors["blk.14.ffn_down.weight"].name != "blk.18.ffn_down.weight"
    ):
        raise ValueError("Incorrect final layer")
    struct.pack_into("<Q", header, 8, len(tensors))
    header.extend(bytes(-len(header) % rd.alignment))
    return (header, tensors, len(header) + offset), kept_widths


def checked(file=READY):
    cfg = config()
    doc = parent.STORE.load(file, cfg)
    base = head(FULL).read_bytes()
    if checksum(head(FULL)) != cfg["gain"] or set(doc["heads"]) != set(SCALES):
        raise ValueError("Changed output weights")
    for arm, ratio in SCALES.items():
        if checksum(head(arm)) != doc["heads"][arm] or head(
            arm
        ).read_bytes() != gain.scale(base, ratio):
            raise ValueError("Unexpected head change")
    ref = doc["short"]
    if (
        not 0 < ref["parameters"] < cfg["base"]["parameters"]
        or not 0 < ref["bytes"] < cfg["base"]["bytes"]
        or MODEL.stat().st_size + ADAPTER.stat().st_size != ref["bytes"]
    ):
        raise ValueError("Missing deployment reduction")
    return doc


def deployment(arm):
    head(arm)
    n, ref, files, v = fit.deployment(FULL)
    if arm in SHORT:
        return n + len(DROP), checked()["short"], (MODEL, ADAPTER), v
    return n, ref, files, v


def run():
    import bit_tensors

    verify = depth.tr.r.t.a.verify
    if READY.exists():
        return verify(checked()["short"], (MODEL, ADAPTER))
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    n, ref, files, _ = fit.deployment(FULL)
    verify(ref, files)
    gg = bit_tensors.library()
    model, adapter = (gg.GGUFReader(str(p)) for p in files)
    plan, widths = layout(model)
    if n != 7 or adapter.fields["adapter.lora.alpha"].contents() != 2:
        raise ValueError("Changed original deployment")
    src = {t.name: t.data.copy() for t in adapter.tensors}
    kept = {
        name: value
        for old, value in src.items()
        if (name := packing.renumber(old, DROP))
    }
    params = sum(int(t.n_elements) for t in model.tensors) + sum(
        v.size for v in src.values()
    )
    if params != ref["parameters"] or len(kept) == 0:
        raise ValueError("Original parameter count mismatch")
    count = sum(int(t.n_elements) for t in plan[1].values()) + sum(
        v.size for v in kept.values()
    )
    fit.w.pair.write(gg, ADAPTER, kept)
    info = packing.write_model(gg, model, plan, {}, MODEL, drop=n + len(DROP))
    if list(gg.GGUFReader(str(MODEL)).fields[depth.WIDTH].contents()) != widths:
        raise ValueError("Reloaded widths differ")
    short = {
        "parameters": count,
        "bytes": info["bytes"] + ADAPTER.stat().st_size,
        "model": info["sha256"],
        "adapter": checksum(ADAPTER),
    }
    for arm, ratio in SCALES.items():
        head(arm).write_bytes(gain.scale(head(FULL).read_bytes(), ratio))
    doc = {"short": short, "heads": {k: checksum(head(k)) for k in SCALES}}
    verify(short, (MODEL, ADAPTER))
    verify(ref, files)
    parent.STORE.save(READY, cfg, doc, checked)
    print(
        "Verified compact deployment",
        count,
        short["bytes"] + head(FULL).stat().st_size,
        flush=True,
    )


def job():
    from campaign import Work

    return Work(
        "delivery-cut",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--delivery-cut"),
        (fit.READY, parent.marker(fit.RESET)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
