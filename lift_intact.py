"""Lift a trained down-projection update through the exact channel deletion map."""

import block_cut as cut
import state_bridge as bridge
import state_protect as p
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = p.ROOT / "lift"
DONE = ROOT / "verified.json"
RECIPIENT = cut.SOURCE
DONOR = bridge.s.n.SOURCE
WIDTH = cut.f.PAD
SEED = 723814
FILES = {
    "lift-mapped": "Intact, lifted",
    "lift-half": "Intact, half",
    "lift-shuffle": "Intact, shuffled",
    "lift-random": "Intact, random sites",
}
SOURCES = ("guard-strong", "guard-random")
PRIMARY = ("lift-mapped", "lift-half")
MODEL = cut.o.path(RECIPIENT)


def path(k):
    if k not in FILES:
        raise ValueError("Unknown lifted adapter")
    return ROOT / (k + ".gguf")


def config():
    data = read(cut.DONE)
    cut.validate(data["records"])
    model = read(MODEL.with_suffix(".json"))
    reduced = read(cut.path(DONOR).with_suffix(".json"))
    if (
        model["sha256"] != data["config"]["parent"]
        or data["files"][DONOR] != reduced["sha256"]
        or reduced["plan"] != digest(data["records"])
        or model["bytes"] != MODEL.stat().st_size
        or reduced["bytes"] != cut.path(DONOR).stat().st_size
        or model["parameters"] - cut.SAVED != reduced["parameters"]
        or model["bytes"] - cut.BYTES != reduced["bytes"]
    ):
        raise ValueError("Changed model lineage")
    hashes = {}
    for k in SOURCES:
        rec = read(p.marker(k))
        if rec["digest"] != digest(rec["data"]):
            raise ValueError("Changed donor receipt")
        p.validate(k, rec["data"])
        hashes[k] = rec["data"]["edits"][k]["sha256"]
    return {
        "version": 1,
        "donor": reduced["sha256"],
        "model": model["sha256"],
        "base_bytes": model["bytes"],
        "base_parameters": model["parameters"],
        "adapter_parameters": cut.f.N * (WIDTH + cut.f.HIDDEN) * p.s.d.RANK,
        "adapters": hashes,
        "seed": SEED,
        "lineage": reduced["plan"],
    }


def indices(layer):
    import torch

    if not 0 <= layer < cut.f.N:
        raise ValueError("Unknown layer")
    drop = read(cut.DONE)["records"][layer][DONOR]["drop"]
    return (
        torch.arange(WIDTH)
        .reshape(cut.COUNT, cut.BLOCK)[[n for n in range(cut.COUNT) if n not in drop]]
        .flatten()
    )


def check_parents(g, cfg):
    import numpy as np

    if checksum(MODEL) != cfg["model"] or checksum(cut.path(DONOR)) != cfg["donor"]:
        raise ValueError("Changed checkpoint")
    source = cut.f.o.table(g.GGUFReader(str(MODEL)))
    reduced = cut.f.o.table(g.GGUFReader(str(cut.path(DONOR))))
    positions = {key: i for i in range(cut.f.N) for key in cut.f.o.names(i)}
    records = read(cut.DONE)["records"]
    for name, t in source.items():
        u = reduced[name]
        if name in positions:
            i = positions[name]
            ref = cut.select_tensor(t, i, records[i][DONOR]["drop"])
        else:
            ref = t.data
        if t.tensor_type != u.tensor_type or not np.array_equal(
            ref.reshape(-1), u.data.reshape(-1)
        ):
            raise ValueError("Unmatched source weights")


def lift(k, pairs, ids, width=WIDTH):
    import torch

    path(k)
    if k == "lift-shuffle":
        rng = torch.Generator().manual_seed(SEED)
        ids = [row[torch.randperm(len(row), generator=rng)] for row in ids]
    elif k == "lift-half":
        pairs = [(a, (b.float() / 2).half()) for a, b in pairs]
    return p.s.d.padded(pairs, ids, width)


def run():
    import torch

    torch.set_num_threads(2)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    g = bridge.fold.base.tensors.library()
    check_parents(g, cfg)
    ids = [indices(i) for i in range(cut.f.N)]
    edits = {}
    for k in FILES:
        src = SOURCES[int(k == "lift-random")]
        orig = bridge.load_adapter(
            g, p.path(src), cfg["adapters"][src], cut.WIDTH, "cpu"
        )
        full = lift(k, orig, ids)
        pairs = p.s.d.export(g, path(k), full)
        for active, (a, b), (x, y) in zip(ids, orig, pairs, strict=True):
            mask = torch.ones(WIDTH, dtype=torch.bool)
            mask[active] = False
            if x[:, mask].count_nonzero() or not torch.equal(
                y, b / 2 if k == "lift-half" else b
            ):
                raise ValueError("Inactive channel or output changed")
            if k != "lift-shuffle":
                if not torch.equal(x[:, active], a):
                    raise ValueError("Failed inverse gather")
            elif torch.equal(x[:, active], a) or not torch.equal(
                x[:, active].sort().values, a.sort().values
            ):
                raise ValueError("Incorrect shuffle")
        edits[k] = {"sha256": checksum(path(k)), "bytes": path(k).stat().st_size}
        print(k, edits[k]["bytes"], flush=True)
    if cfg != config():
        raise ValueError("Inputs changed")
    validate(edits)
    write(DONE, {"config": cfg, "edits": edits, "digest": digest(edits)})


def validate(edits):
    if (
        set(edits) != set(FILES)
        or len({v["sha256"] for v in edits.values()}) != len(FILES)
        or len({v["bytes"] for v in edits.values()}) != 1
    ):
        raise ValueError("Missing or duplicate treatment")
    for k in FILES:
        if edits[k] != {"sha256": checksum(path(k)), "bytes": path(k).stat().st_size}:
            raise ValueError("Different adapter")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["edits"]):
        raise ValueError("Changed lift")
    validate(doc["edits"])
    return doc["edits"]


def job():
    from campaign import Work

    return Work(
        "lift-intact",
        DONE,
        ("./torch-run", "lift_intact.py"),
        (cut.DONE, *(p.marker(k) for k in SOURCES)),
    )


if __name__ == "__main__":
    run()
