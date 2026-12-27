"""Cross the selected allocation with exactly which layers get organized."""

import argparse
import fcntl
import random

import source_map as s
from binding_portable import checksum
from inquiry import write
from width_study import read

t = s.p.t
f = s.p.f
DONE = s.p.BASE / "order.json"
CONTROL_DONE = s.p.BASE / "uniform.json"
MIXED = {
    "layout-none": "Sort none",
    "layout-selected": "Sort seven",
    "layout-other": "Sort nineteen",
}


UNIFORM = {
    "layout-q3-selected": "Q3 sort seven",
    "layout-q3-other": "Q3 sort nineteen",
}
KEYS = {**MIXED, **UNIFORM}
RANDOM = {"layout-draw-a": 815227, "layout-draw-b": 1019209}
RANDOM_DONE = s.p.BASE / "draws.json"


def marker(k):
    if k in RANDOM:
        return RANDOM_DONE
    return CONTROL_DONE if k in UNIFORM else DONE


def path(k):
    if k not in KEYS and k not in RANDOM:
        raise ValueError("Unknown ordering")
    return t.FOLDER / (k + ".gguf")


def layouts(plan):
    selected = set(s.choices(plan))
    return {
        "layout-none": [],
        "layout-selected": sorted(selected),
        "layout-other": sorted(set(range(s.N)) - selected),
    }


def spec():
    ref = s.checked("action")
    return {
        "version": 1,
        "model": ref["sha256"],
        "original": t.checked("plain")["sha256"],
        "base": t.checked("plain")["base"],
        "allocation": ref["allocation"],
        "parameters": ref["parameters"],
        "bytes": ref["bytes"],
        "source": ref["source"],
    }


def uniform_spec():
    mixed = spec()
    base = t.checked("energy")
    if base["parameters"] != mixed["parameters"]:
        raise ValueError("Unequal parameter counts")
    return {
        "version": 1,
        "source": mixed["source"],
        "model": base["sha256"],
        "original": mixed["original"],
        "bytes": base["bytes"],
        "parameters": base["parameters"],
        "selected_by": mixed["model"],
        "allocation": mixed["allocation"],
    }


def positions(k, cfg):
    if k in RANDOM:
        return sorted(random.Random(RANDOM[k]).sample(range(s.N), s.N - sum(s.LIMITS)))
    return layouts(cfg["allocation"])[k.replace("layout-q3-", "layout-")]


def checked(k):
    recorded = read(marker(k))
    cfg = uniform_spec() if k in UNIFORM or k in RANDOM else spec()
    meta = read(path(k).with_suffix(".json"))
    if (
        recorded["config"] != cfg
        or meta
        != {
            **cfg,
            "format": k,
            "sorted_layers": positions(k, cfg),
            "sha256": recorded["files"][k],
        }
        or path(k).stat().st_size != cfg["bytes"]
    ):
        raise ValueError("Invalid partial reordering")
    return meta


def unpacked(g, src, plain, choices):
    import numpy as np

    data = {name: plain[name].data for i in range(s.N) for name in f.o.names(i)}
    for i, kind in choices.items():
        key = f.o.names(i)[2]
        qt = s.p.ENC[kind][0]
        x = g.dequantize(src[key].data.reshape(f.HIDDEN, -1), src[key].tensor_type)
        raw = f.pack(np.ascontiguousarray(np.pad(x, ((0, 0), (0, f.EXTRA)))), kind=qt)
        dec = g.dequantize(raw, g.GGMLQuantizationType(qt))
        if np.any(dec[:, f.WIDTH :]) or not np.isfinite(dec).all():
            raise ValueError("Invalid original-order encoding")
        data[key] = raw
    return data


def export(g, action, plain, cfg, k, sorted_layers, *, destination=None):
    file = path(k) if destination is None else destination
    import numpy as np

    original = {
        name for i in range(s.N) if i not in sorted_layers for name in f.o.names(i)
    }
    if not original <= set(plain):
        raise ValueError("Missing projection")
    tmp = file.with_suffix(".partial")
    header = bytes(action.data[: action.data_offset])
    with tmp.open("wb") as dest:
        dest.write(header)
        for a in action.tensors:
            data = plain[a.name] if a.name in original else a.data
            if dest.tell() != a.data_offset or data.nbytes != a.n_bytes:
                raise ValueError("Incompatible layer layout")
            if dest.write(memoryview(data).cast("B")) != data.nbytes:
                raise ValueError("Short write")
    reopened = g.GGUFReader(str(tmp))
    if (
        tmp.stat().st_size != cfg["bytes"]
        or bytes(reopened.data[: reopened.data_offset]) != header
    ):
        raise ValueError("Altered header")
    for a, b in zip(action.tensors, reopened.tensors, strict=True):
        expected = plain[a.name] if a.name in original else a.data
        if a.name != b.name or not np.array_equal(b.data.ravel(), expected.ravel()):
            raise ValueError("Failed reordering check")
    sha = checksum(tmp)
    if file.exists() and sha != checksum(file):
        raise ValueError("Changed layout")
    tmp.replace(file)
    write(
        file.with_suffix(".json"),
        {**cfg, "format": k, "sorted_layers": sorted_layers, "sha256": sha},
    )
    return sha


def build():
    g = f.o.tensors.library()
    cfg = spec()
    inputs = [
        (s.path("action"), "model"),
        (t.path("plain"), "original"),
        (t.ORIGINAL, "base"),
    ]
    if any(checksum(file) != cfg[key] for file, key in inputs):
        raise ValueError("Wrong model")
    action, regular, trained = [g.GGUFReader(str(file)) for file, _ in inputs]
    plain = unpacked(
        g, f.o.table(trained), f.o.table(regular), s.choices(cfg["allocation"])
    )
    files = {}
    for k, indices in layouts(cfg["allocation"]).items():
        files[k] = export(g, action, plain, cfg, k, indices)
        print("Verified", k, flush=True)
    if len({cfg["model"], *files.values()}) != 4 or any(
        checksum(file) != cfg[key] for file, key in inputs
    ):
        raise ValueError("Changed parent or identical exports")
    write(DONE, {"config": cfg, "files": files})


def controls(group=UNIFORM):
    g = f.o.tensors.library()
    cfg = uniform_spec()
    inputs = [(t.path("energy"), "model"), (t.path("plain"), "original")]
    if any(checksum(file) != cfg[key] for file, key in inputs):
        raise ValueError("Wrong input")
    energy, plain = [g.GGUFReader(str(file)) for file, _ in inputs]
    base = {a.name: a.data for a in plain.tensors}
    if any(
        a.tensor_type != b.tensor_type or a.name != b.name
        for a, b in zip(energy.tensors, plain.tensors, strict=True)
    ):
        raise ValueError("Inconsistent encodings")
    files = {k: export(g, energy, base, cfg, k, positions(k, cfg)) for k in group}
    if len({cfg["model"], cfg["original"], *files.values()}) != 4 or any(
        checksum(file) != cfg[key] for file, key in inputs
    ):
        raise ValueError("Changed source or duplicate layout")
    write(marker(next(iter(group))), {"config": cfg, "files": files})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--uniform", action="store_true")
    choice.add_argument("--random", action="store_true")
    args = p.parse_args()
    group = RANDOM if args.random else UNIFORM if args.uniform else MIXED
    with (s.p.BASE / "order.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not marker(next(iter(group))).is_file():
            if group is MIXED:
                build()
            else:
                controls(group)
        for k in group:
            checked(k)
