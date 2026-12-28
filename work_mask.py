"""Zero adapter columns that physical narrowing would delete, retaining the wide base."""

import work_orientation as o
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

f, l = o.f, o.l
DONE = f.ROOT / "mask" / "complete.json"
SOURCES = {"mask-intact-parent": o.PARENTS, "mask-intact-full": o.TARGETS}


def config():
    info = l.config()
    return {
        "version": 1,
        "models": [info["model"], info["donor"]],
        "plan": info["lineage"],
        "inputs": {
            k: f.info(k)["sha256"] for pair in SOURCES.values() for k in pair.values()
        },
    }


def mask(source, small, indices):
    import torch

    result = []
    energy = total = 0.0
    for (a, b), (x, y), ids in zip(source, small, indices, strict=True):
        if (
            ids.ndim != 1
            or len(ids.unique()) != len(ids)
            or int(ids.min()) < 0
            or int(ids.max()) >= a.shape[1]
            or not torch.equal(a[:, ids], x)
            or not torch.equal(b, y)
        ):
            raise ValueError("Adapter lineage mismatch")
        new = torch.zeros_like(a)
        new[:, ids] = x
        result.append((new, b))
        energy += o.energy((new - a).double(), b.double())
        total += o.energy(a.double(), b.double())
    if not 0 < energy < total:
        raise ValueError("No active columns removed")
    return result, energy / total


def run():
    import torch

    torch.set_num_threads(2)
    cfg = config()
    DONE.parent.mkdir(parents=True, exist_ok=True)
    g = l.bridge.fold.base.tensors.library()
    l.check_parents(g, l.config())
    indices = [l.indices(i) for i in range(l.cut.f.N)]
    edits = {}
    for key, pair in SOURCES.items():
        wide, narrow = (
            l.bridge.load_adapter(
                g, f.path(pair[kind]), cfg["inputs"][pair[kind]], width, "cpu"
            )
            for kind, width in (("intact", l.WIDTH), ("cut", l.cut.WIDTH))
        )
        factors, removed = mask(wide, narrow, indices)
        path = f.path(key)
        f.s.d.export(g, path, factors)
        sha = checksum(path)
        after = l.bridge.load_adapter(g, path, sha, l.WIDTH, "cpu")
        if any(
            not torch.equal(x, y)
            for orig, restored in zip(factors, after, strict=True)
            for x, y in zip(orig, restored, strict=True)
        ):
            raise ValueError("Changed adapter")
        edits[key] = {"sha256": sha, "removed": removed, "bytes": path.stat().st_size}
        print(key, removed, flush=True)
    if cfg != config():
        raise ValueError("Changed sources")
    validate(edits)
    write(DONE, {"config": cfg, "edits": edits, "digest": digest(edits)})
    checked()


def validate(edits):
    if set(edits) != set(SOURCES) or len({v["sha256"] for v in edits.values()}) != len(
        SOURCES
    ):
        raise ValueError("Missing masks")
    for k, v in edits.items():
        if (
            checksum(f.path(k)) != v["sha256"]
            or not 0 < v["removed"] < 1
            or f.path(k).stat().st_size != v["bytes"]
            or v["bytes"] != f.path(SOURCES[k]["intact"]).stat().st_size
        ):
            raise ValueError("Unverified mask")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["edits"]):
        raise ValueError("Changed inputs")
    validate(doc["edits"])
    return doc["edits"]


def job():
    from campaign import Work

    return Work("work-mask", DONE, ("./torch-run", "work_mask.py"), (o.DONE,))


if __name__ == "__main__":
    run()
