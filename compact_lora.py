"""Train down-projection adapters *after* physical reduction. Compare Q3 merges."""

import math
import random
import shutil

import down_lora as d
import renamed_paths as r
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

p, base, x, e = r.p, r.base, r.x, r.e
ROOT = r.ROOT / "lora"
DONE = ROOT / "training.json"
SEED = 287015
ARMS = {"source": "Source LoRA", "random": "Random LoRA"}
MERGE = {"repack": None, "merged-source": "source", "merged-random": "random"}
FILES = {
    **ARMS,
    "repack": "Encode again",
    "merged-source": "Source merged",
    "merged-random": "Random merged",
}
MODE = p.quick.MODE


def path(k):
    if k not in FILES:
        raise ValueError("Unknown file")
    return ROOT / (k + ".gguf")


def remap(orders, keep, size):
    """Map the wider model's source columns to the protected compact layout."""
    rng = random.Random(SEED)
    out = {k: [] for k in ARMS}
    for order, kept in zip(orders, keep, strict=True):
        pos = {old: i for i, old in enumerate(kept)}
        if (
            sorted(order) != list(range(len(order)))
            or not 0 < size < len(kept)
            or len(pos) != len(kept)
            or not set(kept) <= set(order)
            or not set(order[:size]) <= pos.keys()
        ):
            raise ValueError("Missing protected channel")
        out["source"].append([pos[j] for j in order[:size]])
        out["random"].append(rng.sample(range(len(kept)), size))
    return out


def placement():
    order = p.f.checked()["order"]
    keep = p.select(order)[r.SOURCE]
    if digest(keep) != p.checked(r.SOURCE)["order"]:
        raise ValueError("Order changed")
    return remap(order, keep, p.f.BLOCK)


def spec():
    return {
        "version": 1,
        "parent": p.checked(r.SOURCE)["sha256"],
        **p.budget(x.checked(p.SOURCE)),
        "seed": SEED,
        "rate": d.RATE,
        "rank": d.RANK,
        "alpha": d.ALPHA,
        "locations": digest(placement()),
        "curriculum": digest(r.curriculum("name-fresh")),
        "steps": r.STEPS,
        "library": checksum(x.b.f.o.LIB),
    }


def combined(w, factors):
    import torch

    target = w.float()
    if factors is not None:
        a, b = factors
        if a.shape != (d.RANK, w.shape[1]) or b.shape != (w.shape[0], d.RANK):
            raise ValueError("Bad down projection")
        target = target + (d.ALPHA / d.RANK) * (b.float() @ a.float())
    if not torch.isfinite(target).all():
        raise ValueError("Nonfinite target")
    return target


def export(g, source, compact, k, factors):
    """Repack all and only the down matrices. Repack-only measures encoding drift."""
    if k not in MERGE or (MERGE[k] is None) != (factors is None):
        raise ValueError("Unexpected export")
    file = path(k)
    tmp = file.with_suffix(".partial")
    src = p.path(r.SOURCE)
    shutil.copyfile(src, tmp)
    spans = []
    with tmp.open("r+b") as dest:
        for i, (_, _, weight) in enumerate(compact):
            t = source[x.b.f.o.names(i)[2]]
            target = combined(weight, None if factors is None else factors[i])
            raw = x.b.f.pack(target.contiguous().cpu().numpy()).tobytes()
            if t.tensor_type.name != "Q3_K" or len(raw) != t.n_bytes:
                raise ValueError("Bad output packing")
            offset = int(t.data_offset)
            dest.seek(offset)
            dest.write(raw)
            spans.append((offset, raw))
    r.n.equal_outside(src, tmp, spans)
    book = x.b.f.o.table(g.GGUFReader(str(tmp)))
    if (
        sum(int(t.n_elements) for t in book.values())
        != p.budget(x.checked(p.SOURCE))["parameters"]
    ):
        raise ValueError("Output size changed")
    loaded = [
        (gate, up, base.tensors.decode(book[x.b.f.o.names(i)[2]], "cuda"))
        for i, (gate, up, _) in enumerate(compact)
    ]
    tmp.replace(file)
    return loaded


def run():
    import torch

    from host_snapshot import fingerprint

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = spec()
    ids = placement()
    items = r.curriculum("name-fresh")
    records = {}
    with p.f.deployed() as (engine, g, panels, raw):
        source = base.decode(g, p.path(r.SOURCE), cfg["parent"])
        original = base.core.remember(engine)
        compact = [
            tuple(base.tensors.decode(source[k], "cuda") for k in x.b.f.o.names(i))
            for i in range(p.f.N)
        ]
        try:
            base.core.restore(engine, compact)
            before = base.logits(engine, panels)
            if base.measurements(before, panels) != p.checked(r.SOURCE)["encoded"]:
                raise ValueError("Mismatched protected reference")
            fp = fingerprint(engine.model)
            batches = [r.encode(engine, v) for v in r.PANELS]

            def verify():
                if fingerprint(engine.model) != fp:
                    raise ValueError("Changed model after removal")
                base.check_equal(before, base.logits(engine, panels))

            def record(k, losses):
                scores = [r.measure(engine, b) for b in batches]
                records[k] = {
                    "losses": losses,
                    "scores": scores,
                    "guards": base.measurements(base.logits(engine, panels), panels),
                    "sha256": checksum(path(k)),
                    "bytes": path(k).stat().st_size,
                }
                print(k, [(m["exact"], m["preferred"]) for m in scores], flush=True)

            adapters = {}
            for k in ARMS:
                torch.manual_seed(SEED)
                idx = torch.tensor(ids[k], device="cuda")
                params = d.init(idx, "cuda")
                with torch.enable_grad(), d.install(engine, params, idx):
                    losses = r.optimize(
                        engine, [v for pair in params for v in pair], items, d.RATE
                    )
                verify()
                factors = d.padded(params, idx, p.WIDTH)
                with d.install(engine, factors):
                    active = base.logits(engine, panels)
                verify()
                adapters[k] = d.export(g, path(k), factors)
                with d.install(engine, adapters[k]):
                    base.check_equal(active, base.logits(engine, panels))
                    record(k, losses)
                verify()
            for k, key in MERGE.items():
                edited = export(g, source, compact, k, adapters.get(key))
                try:
                    base.core.restore(engine, edited)
                    record(k, [])
                finally:
                    base.core.restore(engine, compact)
                verify()
                del edited
        finally:
            base.core.restore(engine, original)
        base.check_equal(raw, base.logits(engine, panels))
    data = {"spec": cfg, "results": records, "digest": digest(records)}
    validate(data)
    write(DONE, data)
    checked()


def validate(data):
    cfg = spec()
    records = data["results"]
    if (
        data["spec"] != cfg
        or set(records) != set(FILES)
        or digest(records) != data["digest"]
    ):
        raise ValueError("Changed fit")
    for key, v in records.items():
        size = path(key).stat().st_size
        if (
            v["bytes"] != size
            or (key in MERGE and size != cfg["bytes"])
            or (key in ARMS and not 0 < size < cfg["bytes"] // 100)
            or len(v["losses"]) != (r.STEPS if key in ARMS else 0)
            or any(
                len(row) != 4 or not all(0 <= n < math.inf for n in row)
                for row in v["losses"]
            )
            or len(v["scores"]) != 2
            or any(
                not math.isfinite(m["margin"])
                or not 0 <= m["preferred"] <= 6
                or not 0 <= m["exact"] <= 12
                for m in v["scores"]
            )
        ):
            raise ValueError("Invalid compact fit")
    return records


def checked():
    return validate(read(DONE))


def jobs():
    from campaign import Work

    yield Work(
        "compact-down-fit",
        DONE,
        ("./torch-run", "compact_lora.py"),
        (p.DONE, p.marker(r.SOURCE), r.DONE),
    )


if __name__ == "__main__":
    if not DONE.exists():
        run()
    else:
        checked()
