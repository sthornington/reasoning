"""Delete one of three causally tested blocks while preserving all surviving weights."""

from pathlib import Path

import dense_three_digit_path as digit
import dense_three_route_fit as parent
from binding_portable import checksum
from width_study import read

depth, j = digit.t.f, digit.j
SCRIPT = Path(__file__)
ROOT = digit.ROOT / "deletions"
READY = ROOT / "export.json"
BASE, RESET = "original", "restore"
KEY = "keep4"
CUTS = {f"omit{k}": k for k in digit.LINKS}
ORDER = (BASE, *CUTS, RESET)


def before():
    return parent.deployment(KEY, parent.BOTH)


def config():
    return {
        "script": checksum(SCRIPT),
        "selection": read(digit.marker(digit.RESET))["digest"],
        "layout": read(depth.READY)["digest"],
        "parent": before()[1],
        "original": depth.c.deployment(depth.c.BOTH)[1],
        "writer": checksum(Path(depth.packing.__file__)),
        "adapter": checksum(Path(depth.c.w.pair.__file__)),
    }


def positions(removed, layer):
    if tuple(removed) != (14, 15, 16, 18) or layer not in digit.LINKS:
        raise ValueError("Wrong original block numbers")
    idx = layer - sum(i < layer for i in removed)
    if idx != digit.SLOTS[digit.LINKS.index(layer)]:
        raise ValueError("Mismatched intervention site")
    return tuple(sorted([*removed, layer])), idx


def paths(name):
    if name not in CUTS:
        raise ValueError("Unexpected physical cut")
    return ROOT / (name + ".gguf"), ROOT / (name + ".lora.gguf")


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    initial = before()[1]
    if set(doc) != set(CUTS) or len({r["model"] for r in doc.values()}) != len(CUTS):
        raise ValueError("Missing or repeated deletion")
    for k, ref in doc.items():
        files = paths(k)
        if (
            ref["bytes"] != sum(v.stat().st_size for v in files)
            or not 0 < ref["bytes"] < initial["bytes"]
            or not 0 < ref["parameters"] < initial["parameters"]
        ):
            raise ValueError("Not a smaller student")
        if verify:
            depth.tr.r.t.a.verify(ref, files)
    return doc


def deployment(name):
    if name in (BASE, RESET):
        return before()
    return 5, checked()[name], paths(name), before()[-1]


def export():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    gg = bit_tensors.library()
    _, ref, files, _ = before()
    _, origin, src = depth.c.deployment(depth.c.BOTH)
    verify = depth.tr.r.t.a.verify
    verify(ref, files)
    verify(origin, src)
    full = gg.GGUFReader(str(src[0]))
    kept = gg.GGUFReader(str(files[0]))
    adapter = gg.GGUFReader(str(files[1]))
    if adapter.fields["adapter.lora.alpha"].contents() != 2:
        raise ValueError("Unexpected adapter scale")
    original = depth.checked()[KEY]["drop"]
    records = {}
    for name, layer in CUTS.items():
        drop, idx = positions(original, layer)
        dest, side = paths(name)
        layout, widths, params = depth.plan(full, drop)
        written = depth.packing.write_model(gg, full, layout, {}, dest, drop=5)
        reloaded = gg.GGUFReader(str(dest))
        if list(reloaded.fields[depth.WIDTH].contents()) != widths:
            raise ValueError("Wrong channel counts after renumbering")

        def remaining(reader, slot):
            return {
                new: v
                for v in reader.tensors
                if (new := depth.packing.renumber(v.name, (slot,)))
            }

        prior = remaining(kept, idx)
        if (
            set(prior) != {v.name for v in reloaded.tensors}
            or len(prior) != len(kept.tensors) - 9
        ):
            raise ValueError("Wrong number of deleted tensors")
        for v in reloaded.tensors:
            old = prior[v.name]
            if old.tensor_type != v.tensor_type or not np.array_equal(old.data, v.data):
                raise ValueError("Changed a surviving model tensor")
        deltas = {k: v.data.copy() for k, v in remaining(adapter, idx).items()}
        if len(deltas) != len(adapter.tensors) - 2:
            raise ValueError("Unexpected local correction count")
        depth.c.w.pair.write(gg, side, deltas)
        stored = gg.GGUFReader(str(side))
        if (
            stored.fields["adapter.lora.alpha"].contents() != 2
            or {v.name for v in stored.tensors} != set(deltas)
            or any(not np.array_equal(v.data, deltas[v.name]) for v in stored.tensors)
        ):
            raise ValueError("Changed a surviving correction")
        records[name] = {
            "model": written["sha256"],
            "adapter": checksum(side),
            "parameters": params + sum(v.size for v in deltas.values()),
            "bytes": written["bytes"] + side.stat().st_size,
        }
        print(
            "Checked real deletion",
            layer,
            records[name]["parameters"],
            records[name]["bytes"],
            flush=True,
        )
    verify(ref, files)
    verify(origin, src)
    j.c.save(READY, cfg, records, lambda f: checked(f, True))


def job():
    from campaign import Work

    return Work(
        "fifth-export",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--three-fifth"),
        (digit.marker(digit.RESET), parent.marker(KEY)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        export()
