"""Export reduced GGUFs and verify row, low-rank and integer-code correspondence."""

from pathlib import Path

import dense_scale_sixteen_fit as fit
from binding_portable import checksum
from width_study import read

u, d, f, c, j = fit.u, fit.d, fit.f, fit.c, fit.j
ARMS = u.ARMS
MATCH = u.SORTED
ROOT = fit.ROOT / "deploy"
READY = ROOT / "weights.json"
SCRIPT = Path(__file__)


def config():
    return {
        "script": checksum(SCRIPT),
        "writer": checksum(d.SCRIPT),
        "selection": read(fit.READY)["digest"],
        "reference": read(d.READY)["digest"],
        "packing": checksum(u.SCRIPT),
        "fit": checksum(fit.SCRIPT),
    }


def files(m):
    if m not in ARMS:
        raise ValueError("Unknown layout")
    return ROOT / (m + ".gguf"), ROOT / (m + ".lora.gguf")


def deployment(m):
    if m in (c.BASE, c.RESET):
        return d.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def subset(old, k, keep, m):
    import numpy as np

    if ".ffn_down." in old.name:
        return np.fromfile(fit.block(m, k), dtype="u1").reshape(f.W, f.KEEP, f.SIZE)
    return old.data.reshape(d.HIDDEN, -1)[u.columns(keep)]


def audit(old, new, rows, m):
    import numpy as np

    k = d.site(old.name)
    if k not in f.LAYERS:
        return d.audit(old, new, rows, m)
    if (
        new.name != old.name
        or old.tensor_type != new.tensor_type
        or new.tensor_type.name != "Q3_K"
    ):
        raise ValueError("Changed tensor type")
    info = rows[k]
    keep = info["keep"]
    if ".ffn_down." not in old.name:
        expected = old.data.reshape(u.TOTAL, u.UNIT, -1)[keep]
        if tuple(new.shape[:2]) != (f.W, d.WIDTHS[k]) or not np.array_equal(
            expected, new.data.reshape(u.KEEP, u.UNIT, -1)
        ):
            raise ValueError("Gate or up was not moved as selected")
        return 0
    if tuple(new.shape[:2]) != (d.WIDTHS[k], f.W):
        raise ValueError("Wrong down width")
    src = old.data.reshape(f.W, f.GROUPS, f.SIZE)
    dst = new.data.reshape(f.W, f.KEEP, f.SIZE)
    if checksum(fit.block(m, k)) != info["sha"] or not np.array_equal(
        dst, subset(old, k, keep, m)
    ):
        raise ValueError("Weights do not match calibration")
    q, s, init = u.reblock(u.decode(src), keep)
    coeff, scale, after = u.decode(dst)
    if not np.array_equal(q, coeff) or not np.array_equal(s, scale):
        raise ValueError("Moved coefficients changed")
    lo, hi = f.corrected(init, -f.BOUND), f.corrected(init, f.BOUND)
    if np.any(after < np.minimum(lo, hi)) or np.any(after > np.maximum(lo, hi)):
        raise ValueError("Excessive scale correction")
    return int(np.count_nonzero(init != after))


def writer():
    layer = j.d.previous.isolate(d)
    layer.files = files
    layer.audit = audit
    layer.subset = subset
    return layer


def restrict(weights, rows):
    slicer = j.d.previous.isolate(d)
    slicer.f = j.d.previous.isolate(f)
    slicer.f.BLOCK = u.UNIT
    slicer.f.GROUPS = u.TOTAL
    return slicer.restrict(weights, rows)


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    parent = d.checked()["refs"]["fit"]
    if (
        set(doc["refs"]) != set(ARMS)
        or set(doc["changed"]) != set(ARMS)
        or len({r["model"] for r in doc["refs"].values()}) != len(ARMS)
        or len({r["adapter"] for r in doc["refs"].values()}) != len(ARMS)
    ):
        raise ValueError("Missing layout or duplicated export")
    for m, info in doc["refs"].items():
        if (
            info["parameters"] != parent["parameters"]
            or info["bytes"] != parent["bytes"]
            or sum(v.stat().st_size for v in files(m)) != info["bytes"]
            or not 0 < doc["changed"][m] <= len(f.LAYERS) * f.W * f.KEEP
        ):
            raise ValueError("Different deployment budget")
        if verify:
            f.r.t.a.verify(info, files(m))
    return doc


def run():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    rows = fit.checked(verify=True)
    gg = bit_tensors.library()
    _, ref, paths = d.original("padded")
    f.r.t.a.verify(ref, paths)
    base = gg.GGUFReader(str(paths[0]))
    adapter = gg.GGUFReader(str(paths[1]))
    if adapter.fields["adapter.lora.alpha"].contents() != f.a.ALPHA:
        raise ValueError("Unknown rank scale")
    book = {z.name: z.data for z in adapter.tensors}
    refs, changed = {}, {}
    for m in ARMS:
        sub = [row["arms"][m] for row in rows]
        weights = restrict(book, sub)
        dest = files(m)[1]
        f.a.write(gg, dest, weights)
        saved = gg.GGUFReader(str(dest))
        if (
            saved.fields["adapter.lora.alpha"].contents() != f.a.ALPHA
            or set(weights) != {z.name for z in saved.tensors}
            or not all(np.array_equal(z.data, weights[z.name]) for z in saved.tensors)
        ):
            raise ValueError("Reloaded adapter differs")
        model, count, changed[m] = writer().base(gg, base, sub, m)
        refs[m] = {
            "model": model,
            "adapter": checksum(dest),
            "parameters": count + sum(v.size for v in weights.values()),
            "bytes": sum(v.stat().st_size for v in files(m)),
        }
        print(
            "Verified smaller quantization groups",
            m,
            refs[m]["parameters"],
            refs[m]["bytes"],
            flush=True,
        )
    f.r.t.a.verify(ref, paths)
    j.c.save(READY, cfg, {"refs": refs, "changed": changed}, lambda p: checked(p, True))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
