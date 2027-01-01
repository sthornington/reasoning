"""Hold deployment costs fixed while replacing the two halves of block 19."""

from pathlib import Path

import dense_three_digit_report as report
import dense_three_format as word
import dense_three_route_fit as tools
import ffn_residual as packer
from binding_portable import checksum
from width_study import read

p = report.p
t, j, w = p.t, p.j, word.w
SCRIPT = Path(__file__)
ROOT = p.ROOT / "edit"
READY = ROOT / "export.json"
BASE, STACK, CONTROL, ATTENTION, FFN, WHOLE, RESET = ORDER = (
    "base",
    "stack",
    "control15",
    "attention20",
    "ffn20",
    "whole20",
    "restore",
)
CHANGED = (ATTENTION, FFN, WHOLE)
KEY = "keep7"
SLOT, DONOR = 14, 16


def config():
    return {
        "driver": checksum(SCRIPT),
        "reference": word.deployment(word.PLUS)[1],
        "actions": tools.deployment(KEY, tools.BOTH)[1],
        "layout": read(t.f.READY)["digest"],
        "discovery": read(p.marker(p.TRAIN))["digest"],
        "report": checksum(Path(report.__file__)),
        "pack": checksum(Path(packer.__file__)),
        "library": checksum(packer.o.LIB),
        "writer": checksum(Path(t.f.packing.__file__)),
        "adapter": checksum(Path(w.pair.__file__)),
    }


def paths(arm):
    if arm not in ORDER:
        raise ValueError("Unknown arm")
    if arm in (BASE, RESET):
        return word.deployment(word.PLUS)[2]
    src = t.f.paths("cost7" if arm == CONTROL else KEY)[0]
    if arm in CHANGED:
        src = ROOT / (arm + ".gguf")
    return src, ROOT / (arm + ".lora.gguf")


def stack(words, route):
    import numpy as np

    out = dict(words)
    if set(words) != set(route):
        raise ValueError("Mismatched adapter")
    stem = "blk.18.ffn_down.weight"
    for name in words:
        a = words[name]
        b = route[name]
        if name not in (stem + w.A, stem + w.B):
            if not np.array_equal(a, b):
                raise ValueError("Unrelated weights changed")
            continue
        x, y = (a, b) if name.endswith(w.A) else (a.T, b.T)
        if (
            x.shape != y.shape
            or len(x) != 16
            or not np.array_equal(x[:9], y[:9])
            or x[9:13].any()
            or y[13:].any()
            or x[14:].any()
            or not x[13].any()
        ):
            raise ValueError("Overlapping corrections")
        z = x.copy()
        z[9:13] = y[9:13]
        out[name] = z if name.endswith(w.A) else z.T.copy()
    return out


def substitutes(gg, base, other):
    import numpy as np

    changes = {}
    tensors = {v.name: v for v in other.tensors}
    error = None
    for v in base.tensors:
        if not v.name.startswith(f"blk.{SLOT}."):
            continue
        src = tensors[v.name.replace(f"blk.{SLOT}.", f"blk.{DONOR}.")]
        if not np.array_equal(src.shape, v.shape):
            raise ValueError("Wrong dimensions")
        data = src.data
        if src.tensor_type != v.tensor_type:
            if not (
                v.name.endswith(".attn_v.weight")
                and src.tensor_type.name == "Q6_K"
                and v.tensor_type.name == "Q4_K"
            ):
                raise ValueError("Unexpected bitwidth")
            x = gg.quants.dequantize(src.data, src.tensor_type).reshape(1024, 2816)
            data = packer.pack(np.ascontiguousarray(x, dtype=np.float32), kind=12)
            result = gg.quants.dequantize(data, v.tensor_type).reshape(x.shape)
            error = float(np.linalg.norm(x - result) / np.linalg.norm(x))
        raw = data.view(np.uint8).ravel()
        if raw.size != v.n_bytes or np.array_equal(raw, v.data.view(np.uint8).ravel()):
            raise ValueError("Inconsistent transplant")
        changes[v.name] = raw
    if (
        len(changes) != 9
        or sum(".attn_" in k for k in changes) != 5
        or sum(".ffn_" in k for k in changes) != 4
        or error is None
        or not 0 < error < 0.2
    ):
        raise ValueError("Bad transplant or conversion")
    return changes, error


def part(edits, arm):
    if arm not in CHANGED:
        raise ValueError("Not a replacement")
    return {
        k: v
        for k, v in edits.items()
        if arm == WHOLE or (arm == ATTENTION) == (".attn_" in k)
    }


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    _, ref, _, _ = word.deployment(word.PLUS)
    files = doc["files"]
    if (
        set(files) != set(ORDER[1:-1])
        or len({v["model"] for v in files.values()}) != 5
        or not 0 < doc["relative"] < 0.2
        or len(doc["net"]) != 3
    ):
        raise ValueError("Missing independent layouts")
    if (
        files[STACK]["model"] != ref["model"]
        or files[CONTROL]["model"] != t.f.checked()["cost7"]["ref"]["model"]
        or files[ATTENTION]["adapter"] != files[STACK]["adapter"]
        or files[WHOLE]["adapter"] != files[FFN]["adapter"]
    ):
        raise ValueError("Weights crossed the wrong boundary")
    for arm, item in files.items():
        if (
            item["parameters"] != ref["parameters"]
            or item["bytes"] != ref["bytes"]
            or sum(x.stat().st_size for x in paths(arm)) != ref["bytes"]
        ):
            raise ValueError("Unmatched cost")
        if verify:
            t.c.tr.r.t.a.verify(item, paths(arm))
    return doc


def deployment(arm):
    n, ref, _, v = word.deployment(word.PLUS)
    if arm not in (BASE, RESET):
        ref = checked()["files"][arm]
    return n, ref, paths(arm), v


def export():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    data = report.panel(p.TRAIN)
    net = [data[f"b{k}"][0][2] for k in p.LINKS]
    print("Whole-block source minus distractor", net, flush=True)
    if net[1] != max(net) or net[1] <= data["cut"][0][2]:
        raise ValueError("Block 20 did not pass the full discovery comparison")
    layout = t.f.checked(verify=True)
    for key, index, expect in (
        (KEY, SLOT, 19),
        ("cost7", SLOT, 15),
        ("keep4", DONOR, 20),
    ):
        order = [i for i in range(26) if i not in layout[key]["drop"]]
        if order[index] != expect:
            raise ValueError("Changed donor or receiver")
    gg = bit_tensors.library()
    verify = t.c.tr.r.t.a.verify
    _, ref, original, _ = word.deployment(word.PLUS)
    _, route, source, _ = tools.deployment(KEY, tools.BOTH)
    verify(ref, original)
    verify(route, source)
    model = gg.GGUFReader(str(original[0]))

    def adapter(path):
        reader = gg.GGUFReader(str(path))
        if reader.fields["adapter.lora.alpha"].contents() != 2:
            raise ValueError("Changed LoRA scale")
        return {q.name: q.data.copy() for q in reader.tensors}

    combined = stack(adapter(original[1]), adapter(source[1]))
    donor, deltas = t.f.paths("keep4")
    changes, error = substitutes(gg, model, gg.GGUFReader(str(donor)))
    updates = adapter(deltas)
    control = adapter(t.f.paths("cost7")[1])
    plan = (
        bytearray(model.data[: model.data_offset]),
        {q.name: q for q in model.tensors},
        original[0].stat().st_size,
    )
    result = {}
    for name in ORDER[1:-1]:
        dest, side = paths(name)
        if name in CHANGED:
            t.f.packing.write_model(gg, model, plan, part(changes, name), dest, drop=7)
        a = dict(combined)
        for suffix in (w.A, w.B):
            label = f"blk.{SLOT}.ffn_down.weight" + suffix
            if name == CONTROL:
                a[label] = control[label]
            elif name in (FFN, WHOLE):
                a[label] = updates[f"blk.{DONOR}.ffn_down.weight" + suffix]
            if a[label].shape != combined[label].shape:
                raise ValueError("Changed local adapter size")
        w.pair.write(gg, side, a)
        saved = adapter(side)
        if saved.keys() != a.keys() or any(
            not np.array_equal(item, saved[k]) for k, item in a.items()
        ):
            raise ValueError("Reopened adapter changed")
        result[name] = {**ref, "model": checksum(dest), "adapter": checksum(side)}
    verify(ref, original)
    verify(route, source)
    j.c.save(
        READY,
        cfg,
        {"files": result, "net": net, "relative": error},
        lambda file: checked(file, True),
    )
    print(
        "Verified equal-size surgery",
        ref["parameters"],
        ref["bytes"],
        error,
        flush=True,
    )


def job():
    from campaign import Work

    return Work(
        "card-edit-export",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--card-edit"),
        (p.marker(p.TRAIN), tools.marker(KEY), word.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        export()
