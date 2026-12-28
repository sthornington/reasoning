"""Transfer the intact order refits back to the physically narrower checkpoint."""

import card_order_fit as f
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

l = f.l
DONE = f.RETURN_RECEIPT
FILES = f.RETURNED
SOURCES = {k: k.replace("return-", "order-intact-") for k in FILES}


def config():
    details = l.config()
    source = f.checked("intact")["edits"]
    return {
        "version": 1,
        "intact": details["model"],
        "model": details["donor"],
        "plan": details["lineage"],
        "bytes": details["base_bytes"] - l.cut.BYTES,
        "parameters": details["base_parameters"] - l.cut.SAVED,
        "adapter_parameters": l.cut.f.N * (l.cut.WIDTH + l.cut.f.HIDDEN) * f.s.d.RANK,
        "donor": details["adapters"][f.r.CUT],
        "lifted": l.checked()[f.r.LIFT]["sha256"],
        "source": {k: source[v]["sha256"] for k, v in SOURCES.items()},
        "layers": {k: source[v]["layers"] for k, v in SOURCES.items()},
    }


def gather(original, lift, refit, active, sites):
    import torch

    if len(set(sites)) != len(sites) or not set(sites) <= set(range(len(original))):
        raise ValueError("Wrong changed layers")
    pairs = []
    keep = total = 0.0
    for i, ((a, b), (x, y), (u, v), ids) in enumerate(
        zip(original, lift, refit, active, strict=True)
    ):
        if (
            ids.ndim != 1
            or len(ids) != a.shape[1]
            or len(ids.unique()) != len(ids)
            or min(ids.tolist()) < 0
            or max(ids.tolist()) >= x.shape[1]
        ):
            raise ValueError("Invalid channel list")
        if (
            not torch.equal(a, x[:, ids])
            or not torch.equal(y, b)
            or not torch.equal(v, b)
            or x.shape != u.shape
            or x.count_nonzero() != a.count_nonzero()
        ):
            raise ValueError("Broken lift or changed output")
        diff = u.float() - x.float()
        if (diff.count_nonzero() > 0).item() != (i in sites):
            raise ValueError("Unregistered change")
        total += float(diff.square().sum(dtype=torch.float64))
        keep += float(diff[:, ids].square().sum(dtype=torch.float64))
        pairs.append((u[:, ids].contiguous(), v))
    if not 0 < keep <= total:
        raise ValueError("Invalid change energy")
    return pairs, keep / total


def run():
    import torch

    torch.set_num_threads(2)
    DONE.parent.mkdir(parents=True, exist_ok=True)
    cfg = config()
    g = l.bridge.fold.base.tensors.library()
    l.check_parents(g, l.config())
    active = [l.indices(i) for i in range(l.cut.f.N)]

    def load(path, sha, width=l.WIDTH):
        return l.bridge.load_adapter(g, path, sha, width, "cpu")

    original = load(f.p.path(f.r.CUT), cfg["donor"], l.cut.WIDTH)
    lifted = load(l.path(f.r.LIFT), cfg["lifted"])
    edits = {}
    for k, src in SOURCES.items():
        refit = load(f.path(src), cfg["source"][k])
        pairs, energy = gather(original, lifted, refit, active, cfg["layers"][k])
        file = f.path(k)
        f.s.d.export(g, file, pairs)
        sha = checksum(file)
        replay = load(file, sha, l.cut.WIDTH)
        if any(
            not torch.equal(u, v)
            for pair, other in zip(pairs, replay, strict=True)
            for u, v in zip(pair, other, strict=True)
        ):
            raise ValueError("Weights changed on reload")
        edits[k] = {"sha256": sha, "bytes": file.stat().st_size, "retained": energy}
        print(k, file.stat().st_size, energy, flush=True)
    if config() != cfg:
        raise ValueError("Source changed")
    validate(edits)
    write(DONE, {"config": cfg, "edits": edits, "digest": digest(edits)})
    checked()


def validate(edits):
    if set(edits) != set(FILES) or len({v["sha256"] for v in edits.values()}) != len(
        FILES
    ):
        raise ValueError("Missing refit")
    for k, v in edits.items():
        if (
            v["sha256"] != checksum(f.path(k))
            or v["bytes"] != f.path(k).stat().st_size
            or v["bytes"] != f.p.path(f.r.CUT).stat().st_size
            or not 0 < v["retained"] <= 1
        ):
            raise ValueError("Unverified export")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or digest(doc["edits"]) != doc["digest"]:
        raise ValueError("Stale transfer")
    validate(doc["edits"])
    return doc["edits"]


def job():
    from campaign import Work

    return Work(
        "return-order-refits",
        DONE,
        ("./torch-run", "card_order_cut.py"),
        (f.marker("intact"),),
    )


if __name__ == "__main__":
    run()
