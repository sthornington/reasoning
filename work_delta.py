"""Preserve unsampled adapter components when suppressing the work response."""

import work_preserve as w
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

f = w.f
FILES = f.DELTA
DONE = f.DELTA_RECEIPT
SCALES = {
    "delta-intact-full": 1.0,
    "delta-intact-half": 0.5,
    "delta-intact-reverse": -1.0,
}
SOURCES = (w.PARENT, "preserve-intact-work", "preserve-intact-replay")


def config():
    trained = w.checked()["edits"]
    return {
        "version": 1,
        "intact": f.l.config()["model"],
        "scales": SCALES,
        "sources": {
            k: (trained[k] if k in trained else f.info(k))["sha256"] for k in SOURCES
        },
        "bytes": f.path(w.PARENT).stat().st_size,
    }


def change(source, guard, replay, scale):
    import torch

    if scale not in SCALES.values():
        raise ValueError("Unregistered strength")
    result = []
    old = added = 0.0
    for (a, b), (u, v), (x, y) in zip(source, guard, replay, strict=True):
        if (
            a.shape != u.shape
            or a.shape != x.shape
            or not torch.equal(b, v)
            or not torch.equal(b, y)
        ):
            raise ValueError("Mismatched factors")
        m = (a.float() + scale * (u.float() - x.float())).to(a)
        if not torch.isfinite(m).all() or torch.equal(m, a):
            raise ValueError("Unchanged or invalid edit")
        old += float(a.float().square().sum(dtype=torch.float64))
        added += float((m.float() - a.float()).square().sum(dtype=torch.float64))
        result.append((m, b))
    if not 0 < added < old:
        raise ValueError("Unexpected change size")
    return result, (added / old) ** 0.5


def run():
    import torch

    torch.set_num_threads(2)
    DONE.parent.mkdir(parents=True, exist_ok=True)
    cfg = config()
    g = f.l.bridge.fold.base.tensors.library()

    def load(k, sha):
        return f.l.bridge.load_adapter(g, f.path(k), sha, f.l.WIDTH, "cpu")

    inputs = [load(k, cfg["sources"][k]) for k in SOURCES]
    edits = {}
    for k, scale in SCALES.items():
        pairs, ratio = change(*inputs, scale)
        f.s.d.export(g, f.path(k), pairs)
        sha = checksum(f.path(k))
        restored = load(k, sha)
        if any(
            not torch.equal(x, y)
            for a, b in zip(pairs, restored, strict=True)
            for x, y in zip(a, b, strict=True)
        ):
            raise ValueError("Mismatched export")
        edits[k] = {"sha256": sha, "bytes": f.path(k).stat().st_size, "ratio": ratio}
        print(k, ratio, flush=True)
    if cfg != config():
        raise ValueError("Source changed")
    validate(cfg, edits)
    write(DONE, {"config": cfg, "edits": edits, "digest": digest(edits)})
    checked()


def validate(cfg, edits):
    if set(edits) != set(FILES) or len({v["sha256"] for v in edits.values()}) != len(
        FILES
    ):
        raise ValueError("Incomplete contrast")
    for k, v in edits.items():
        if (
            v["sha256"] != checksum(f.path(k))
            or v["bytes"] != cfg["bytes"]
            or v["bytes"] != f.path(k).stat().st_size
            or not 0 < v["ratio"] < 1
        ):
            raise ValueError("Invalid recovered weights")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["edits"]):
        raise ValueError("Unverified edit")
    validate(doc["config"], doc["edits"])
    return doc["edits"]


def job():
    from campaign import Work

    return Work("work-difference", DONE, ("./torch-run", "work_delta.py"), (w.DONE,))


if __name__ == "__main__":
    run()
