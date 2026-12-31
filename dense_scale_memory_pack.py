"""Physically slice each score ranking at two compression levels without refitting."""

from pathlib import Path

import dense_scale_memory as study
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
d, f, j, c = study.d, study.f, study.j, study.c
ROOT = study.ROOT / "deploy"
READY = ROOT / "files.json"
ARMS = study.ARMS
MATCH = ARMS[0]


def config():
    return {
        "script": checksum(SCRIPT),
        "writer": checksum(d.SCRIPT),
        "masks": read(study.READY)["digest"],
        "source": d.original("padded")[1],
    }


def files(m):
    if m not in ARMS:
        raise ValueError("Unknown ranking")
    return ROOT / (m + ".gguf"), ROOT / (m + ".lora.gguf")


def deployment(m):
    if m in (c.BASE, c.RESET):
        return d.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def budget(n):
    if n not in study.CUTS:
        raise ValueError("Unknown size")
    drop = len(f.LAYERS) * n
    adapter = 14 * n * f.BLOCK * 4
    return (drop * f.W * 3 * f.BLOCK + adapter, drop * f.W * 3 * f.SIZE + 2 * adapter)


def writer(m):
    _, n = study.LAYOUT[m]
    isolate = j.d.previous.isolate
    pack = isolate(d)
    pack.f = isolate(f)
    pack.f.KEEP = f.GROUPS - n
    pack.WIDTHS = [
        f.BLOCK * (pack.f.KEEP if k in f.LAYERS else f.GROUPS) for k in range(26)
    ]
    pack.ADAPTER_DROP = 14 * n * f.BLOCK * 4
    pack.files = lambda _: files(m)
    return pack


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    refs = doc["refs"]
    if set(refs) != set(ARMS) or len({v["model"] for v in refs.values()}) != len(ARMS):
        raise ValueError("Missing or identical base")
    parent = d.original("padded")[1]
    coarse = d.checked()["refs"]["fit"]
    for m, ref in refs.items():
        n = study.LAYOUT[m][1]
        params, payload = budget(n)
        if (
            parent["parameters"] - ref["parameters"] != params
            or ref["bytes"] + payload - parent["bytes"] not in (96, 128)
            or ref["bytes"] != sum(path.stat().st_size for path in files(m))
            or n == 14
            and any(ref[k] != coarse[k] for k in ("parameters", "bytes"))
        ):
            raise ValueError("Wrong budget")
        if verify:
            f.r.t.a.verify(ref, files(m))
    for n in study.CUTS:
        if len({r["bytes"] for m, r in refs.items() if study.LAYOUT[m][1] == n}) != 1:
            raise ValueError("Unmatched deployment costs")
    return doc


def run():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    frozen = study.checked()
    gg = bit_tensors.library()
    _, ref, paths = d.original("padded")
    f.r.t.a.verify(ref, paths)
    base = gg.GGUFReader(str(paths[0]))
    adapter = gg.GGUFReader(str(paths[1]))
    if adapter.fields["adapter.lora.alpha"].contents() != f.a.ALPHA:
        raise ValueError("Source scale changed")
    book = {v.name: v.data for v in adapter.tensors}
    refs = {}
    for m in ARMS:
        out = writer(m)
        rows = [{"keep": z["keep"][m]} for z in frozen]
        weights = out.restrict(book, rows)
        target = files(m)[1]
        f.a.write(gg, target, weights)
        reload = gg.GGUFReader(str(target))
        if (
            reload.fields["adapter.lora.alpha"].contents() != f.a.ALPHA
            or set(weights) != {t.name for t in reload.tensors}
            or not all(np.array_equal(t.data, weights[t.name]) for t in reload.tensors)
        ):
            raise ValueError("Serialized adapter differs")
        sha, count, changes = out.base(gg, base, rows, "cut")
        if changes:
            raise ValueError("Stored coefficients changed")
        refs[m] = {
            "model": sha,
            "adapter": checksum(target),
            "parameters": count + sum(x.size for x in weights.values()),
            "bytes": sum(t.stat().st_size for t in files(m)),
        }
        print(
            "Verified memory cut",
            m,
            refs[m]["parameters"],
            refs[m]["bytes"],
            flush=True,
        )
    f.r.t.a.verify(ref, paths)
    j.c.save(READY, cfg, {"refs": refs}, lambda tmp: checked(tmp, True))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
