"""Serialize the four position fits at exactly the previous physical budget."""

from pathlib import Path

import dense_scale_location_fit as u
from binding_portable import checksum
from width_study import read

d, f, j, c = u.d, u.f, u.j, u.c
ROOT = u.ROOT / "deploy"
SCRIPT = Path(__file__)
READY = ROOT / "files.json"
ARMS = u.ARMS


def files(m):
    if m not in ARMS:
        raise ValueError("Unknown calibration")
    adapter = ROOT / "reselect.lora.gguf" if m == u.FREE else d.files("fit")[1]
    return ROOT / (m + ".gguf"), adapter


def config():
    return {
        "script": checksum(SCRIPT),
        "writer": checksum(d.SCRIPT),
        "corrections": read(u.READY)["digest"],
        "original": read(d.READY)["digest"],
    }


def writer(m):
    files(m)
    iso = j.d.previous.isolate
    layer = iso(d)
    layer.f = iso(f)
    layer.f.get_delta = lambda k: u.delta(m, k)
    layer.files = files
    return layer


def checked(file=READY, verify=False):
    result = j.c.load(file, config())
    original = d.checked()["refs"]["fit"]
    refs = result["refs"]
    if (
        set(refs) != set(ARMS)
        or len({info["model"] for info in refs.values()} | {original["model"]})
        != len(ARMS) + 1
    ):
        raise ValueError("Indistinct scale edits")
    for m, info in refs.items():
        paths = files(m)
        if (
            info["parameters"] != original["parameters"]
            or info["bytes"] != original["bytes"]
            or info["bytes"] != sum(path.stat().st_size for path in paths)
            or (info["adapter"] == original["adapter"]) != (m != u.FREE)
        ):
            raise ValueError("Adapter or budget mismatch")
        if not 0 < result["changed"][m] <= len(f.LAYERS) * f.W * f.KEEP:
            raise ValueError("Invalid correction count")
        if verify:
            d.r.t.a.verify(info, paths)
    return result


def deployment(m):
    if m in (c.BASE, c.RESET):
        return d.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def run():
    import bit_tensors

    if READY.is_file():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    rows = u.checked()
    _, ref, paths = d.original("padded")
    d.r.t.a.verify(ref, paths)
    gg = bit_tensors.library()
    rd = gg.GGUFReader(str(paths[1]))
    book = {q.name: q.data for q in rd.tensors}
    if rd.fields["adapter.lora.alpha"].contents() != d.a.ALPHA:
        raise ValueError("Wrong adapter")
    selected = [layer[u.FREE] for layer in rows]
    weights = d.restrict(book, selected)
    d.a.write(gg, files(u.FREE)[1], weights)
    extra = sum(v.size for v in weights.values())
    reader = gg.GGUFReader(str(paths[0]))
    refs, changed = {}, {}
    for m in ARMS:
        layer = writer(m)
        layout = [v[m] for v in rows]
        model, n, count = layer.base(gg, reader, layout, m)
        changed[m] = count
        refs[m] = {
            "model": model,
            "parameters": n + extra,
            "adapter": checksum(files(m)[1]),
            "bytes": sum(p.stat().st_size for p in files(m)),
        }
        print("Verified position export", m, n + extra, count, flush=True)
    d.r.t.a.verify(ref, paths)
    j.c.save(
        READY, cfg, {"refs": refs, "changed": changed}, lambda file: checked(file, True)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
