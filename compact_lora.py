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
VARIED = {
    "varied-source": "Source, varied order",
    "varied-random": "Random, varied order",
}
CROSSED = {
    "cross-random": "Threshold, random",
    "cross-verdict": "Threshold, mapped",
    "focus-random": "Verdict loss, random",
    "focus-verdict": "Verdict loss, mapped",
}
ALL = {**FILES, **VARIED, **CROSSED}
ADAPTERS = {**ARMS, **VARIED, **CROSSED}
ROTATED = ROOT / "rotated.json"


def rotate(batch, slot):
    """Only move the supplied target card. Preserve both directions together."""
    if slot not in (0, 1, 2) or len(batch) != 16:
        raise ValueError("Invalid position")
    updated = list(batch)
    for j in (5, 11):
        lines = batch[j]["user"].splitlines()
        name = batch[j - 5]["gold"].removeprefix("FACT ")
        if (
            len(lines) != 6
            or not lines[3].startswith(name + " exhibit.")
            or not lines[4].startswith("USGS ")
            or not all(" exhibit. Sample month " in v for v in lines[1:4])
            or batch[j]["gold"].split()[1] + "." != lines[3].split()[-1]
        ):
            raise ValueError("Reading example did not match requested card")
        lines.insert(slot + 1, lines.pop(3))
        updated[j] = {**batch[j], "user": "\n".join(lines)}
    return updated


def lessons(varied):
    batches = r.curriculum("name-fresh")
    if not varied:
        return batches
    # Balance within subject across four epochs, with one extra slot per subject.
    fixed = r.curriculum("name-fixed")
    subjects = sorted({batch[0]["gold"] for batch in fixed})
    if len(subjects) != 11 or any(
        len({v[0]["gold"] for v in fixed[i : i + 11]}) != 11
        for i in range(0, len(fixed), 11)
    ):
        raise ValueError("Unbalanced lessons")
    return [
        rotate(batch, (subjects.index(orig[0]["gold"]) + i // 11) % 3)
        for i, (batch, orig) in enumerate(zip(batches, fixed, strict=True))
    ]


def path(k):
    if k not in ALL:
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


def spec(varied=False):
    return {
        "version": 1,
        "parent": p.checked(r.SOURCE)["sha256"],
        **p.budget(x.checked(p.SOURCE)),
        "seed": SEED,
        "rate": d.RATE,
        "rank": d.RANK,
        "alpha": d.ALPHA,
        "locations": digest(placement()),
        "curriculum": digest(lessons(varied)),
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


def run(varied=False):
    import torch

    from host_snapshot import fingerprint

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = spec(varied)
    ids = placement()
    items = lessons(varied)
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
            for role in ARMS:
                k = "varied-" + role if varied else role
                torch.manual_seed(SEED)
                idx = torch.tensor(ids[role], device="cuda")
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
            for k, key in () if varied else MERGE.items():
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
    validate(data, varied)
    write(ROTATED if varied else DONE, data)
    checked(varied)


def validate(data, varied=False):
    cfg = spec(varied)
    records = data["results"]
    if (
        data["spec"] != cfg
        or set(records) != set(VARIED if varied else FILES)
        or digest(records) != data["digest"]
    ):
        raise ValueError("Changed fit")
    for key, v in records.items():
        size = path(key).stat().st_size
        if (
            v["bytes"] != size
            or (key in MERGE and size != cfg["bytes"])
            or (key in ADAPTERS and not 0 < size < cfg["bytes"] // 100)
            or len(v["losses"]) != (r.STEPS if key in ADAPTERS else 0)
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


def checked(varied=False):
    return validate(read(ROTATED if varied else DONE), varied)


def jobs():
    from campaign import Work

    yield Work(
        "compact-down-fit",
        DONE,
        ("./torch-run", "compact_lora.py"),
        (p.DONE, p.marker(r.SOURCE), r.DONE),
    )


def varied_job():
    import position_choice as pos
    from campaign import Work

    return Work(
        "compact-down-positions",
        ROTATED,
        ("./torch-run", "compact_lora.py", "--varied"),
        (DONE, pos.marker("name-fresh"), pos.marker(r.SOURCE)),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--varied", action="store_true")
    varied = parser.parse_args().varied
    if not (ROTATED if varied else DONE).exists():
        run(varied)
    else:
        checked(varied)
