"""Preserve important Q3_K scale groups when compacting an existing channel set."""

import math

import channel_transfer as transfer
import channel_wide as wide
import trained_order
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

j, m = wide.j, wide.m
SIZES = {24: wide.cross.HI, 19: j.BASE}
METHODS = ("anchor", "fresh", "random")
SEED = 187429
BLOCK = 256


def key(n, method):
    k = f"slot-{n}-{method}"
    if k not in m.SLOTS:
        raise ValueError("Unknown slot layout")
    return k


def done(n):
    if n not in SIZES:
        raise ValueError("Unknown block count")
    return j.ROOT / f"slots-{n}.json"


def base_path(n):
    return wide.paths()[j.BASE] if n == 24 else m.path(j.BASE)


@trained_order.source_snapshot()
def config(n):
    done(n)
    ref = (wide if n == 24 else j).checked()
    info = ref["files"][j.BASE]
    cfg = j.config()
    if info["widths"] != [n * BLOCK] * m.COUNT:
        raise ValueError("Changed individual cut")
    return {
        "version": 1,
        "seed": SEED,
        "blocks": n,
        "reference": digest(ref),
        "baseline": {k: info[k] for k in ("sha256", "widths", "parameters", "bytes")},
        "parent": cfg["parent"],
        "quantizer": cfg["quantizer"],
        "calibration": cfg["calibration"],
        "positions": cfg["positions"],
    }, ref


def layout(ids, importance, seed=None, *, block=BLOCK):
    """Keep positions in selected source blocks and fill holes from the rest."""
    import torch

    n = len(ids)
    if (
        ids.ndim != 1
        or importance.ndim != 1
        or len(importance) % block
        or n % block
        or not 0 < n < len(importance)
        or ids.min() < 0
        or ids.max() >= len(importance)
        or not (ids[1:] > ids[:-1]).all()
        or not torch.isfinite(importance).all()
        or importance.min() < 0
    ):
        raise ValueError("Invalid channel layout")
    kept = torch.zeros_like(importance, dtype=torch.bool)
    kept[ids] = True
    totals = (importance * kept).view(-1, block).sum(1)
    if seed is None:
        rank = totals.argsort(descending=True, stable=True)
    else:
        rank = torch.randperm(
            len(totals), generator=torch.Generator().manual_seed(seed)
        ).to(ids.device)
    blocks = rank[: n // block].sort().values
    slots = (blocks[:, None] * block + torch.arange(block, device=ids.device)).flatten()
    fixed = kept[slots]
    rest = kept.clone()
    rest[slots] = False
    order = slots.clone()
    order[~fixed] = rest.nonzero().flatten()
    if not torch.equal(order.sort().values, ids):
        raise ValueError("Changed the retained set")
    return blocks, order, fixed


def decode(raw):
    import code_fit as codec

    levels, steps = codec.unpack(raw)
    return (levels * steps).bfloat16().float()


def combine(original, fresh, target, frequency, fixed):
    """Each row and 256 columns have two complete, independently decodable options."""
    import torch

    import code_fit as codec

    if (
        original.shape != fresh.shape
        or original.shape != (len(target), target.shape[1] // BLOCK * 110)
        or target.shape[1] % BLOCK
        or frequency.shape != target.shape[1:]
        or fixed.shape != frequency.shape
        or not torch.isfinite(frequency).all()
        or frequency.min() < 0
    ):
        raise ValueError("Incompatible packing candidates")
    levels, steps = codec.unpack(original)
    reassign = torch.where(steps != 0, (target / steps).round().clamp(-4, 3), 0).to(
        levels
    )
    restored = codec.repack(original, torch.where(fixed, levels, reassign))
    a, b = decode(restored), decode(fresh)
    if not torch.equal(a[:, fixed], target[:, fixed]):
        raise ValueError("Failed to preserve stationary columns")

    def cost(w):
        return ((w - target).square() * frequency).view(len(w), -1, BLOCK).sum(2)

    loss, baseline = cost(a), cost(b)
    better = loss < baseline
    packed = torch.where(
        better[:, :, None], restored.view(len(a), -1, 110), fresh.view(len(a), -1, 110)
    ).reshape_as(fresh)
    winner = decode(packed)
    minimal = torch.minimum(loss, baseline)
    if not torch.equal(cost(winner), minimal) or not torch.isfinite(winner).all():
        raise ValueError("Invalid group selection")
    return packed, {
        "anchored": int(better.sum()),
        "total": better.numel(),
        "held": int(fixed.sum()),
        "stationary": int((winner[:, fixed] == target[:, fixed]).sum()),
        "fresh_error": float(baseline.double().sum()),
        "error": float(minimal.double().sum()),
    }


def prepare(gg, engine, n, cfg, ref):
    import torch

    import code_fit as codec

    parent = gg.GGUFReader(str(j.b.o.path(j.b.SOURCE)))
    book = {v.name: v for v in parent.tensors}
    original = j.t.core.remember(engine)
    tokens, ends = j.t.calibration(engine.tok, "cuda")
    pos = j.d.r.pg.sample_points(ends[1][-len(tokens) :])
    samples = j.d.r.pg.capture(engine, tokens, pos)
    orders = {k: [] for k in METHODS}
    updates = {k: [] for k in METHODS}
    stats = []
    for i, (x, (_, _, w), ids) in enumerate(
        zip(samples, original, ref["files"][j.BASE]["indices"], strict=True)
    ):
        if x.shape != (136 * cfg["positions"], j.b.f.PAD):
            raise ValueError("Changed calibration")
        tensor = book[m.f.o.names(i)[2]]
        if tensor.tensor_type.name != "Q3_K":
            raise ValueError("Unexpected projection type")
        raw = torch.from_numpy(tensor.data.reshape(m.f.HIDDEN, -1).copy()).cuda()
        levels, _ = codec.unpack(raw)
        if not torch.equal(codec.repack(raw, levels), raw) or not torch.equal(
            decode(raw), w.float()
        ):
            raise ValueError("Parent codes do not round trip")
        ids = torch.tensor(ids, device="cuda")
        frequency = x.float().square().mean(0)
        importance = frequency * w.float().square().sum(0)
        trial = {}
        for method, seed in (("anchor", None), ("random", SEED + i)):
            blocks, order, fixed = layout(ids, importance, seed)
            wanted = w.index_select(1, order).float()
            reencoded = torch.from_numpy(
                j.b.f.pack(wanted.contiguous().cpu().numpy())
            ).cuda()
            chosen = raw.view(len(w), -1, 110).index_select(1, blocks).flatten(1)
            mixed, info = combine(chosen, reencoded, wanted, frequency[order], fixed)
            trial[method] = info
            orders[method].append(order)
            updates[method].append(mixed.cpu().numpy())
            if method == "anchor":
                orders["fresh"].append(order)
                updates["fresh"].append(reencoded.cpu().numpy())
        stats.append(trial)
        print("Sorted", n, i, flush=True)
    return {k: torch.stack(v) for k, v in orders.items()}, updates, stats


def install(gg, n, k, order, down, ids):
    """Apply the inverse channel lookup to both incoming rows of the compact file."""
    import torch

    reader = gg.GGUFReader(str(base_path(n)))
    tensors = {v.name: v for v in reader.tensors}
    chunks = {}
    for i, (dst, src, packed) in enumerate(zip(order.cpu(), ids, down, strict=True)):
        src = torch.tensor(src)
        if not torch.equal(dst.sort().values, src):
            raise ValueError("Removal set changed")
        mapping = torch.searchsorted(src, dst).numpy()
        for a, name in enumerate(m.f.o.names(i)):
            tensor = tensors[name]
            data = packed if a == 2 else tensor.data.reshape(len(src), -1)[mapping]
            if data.nbytes != tensor.data.nbytes:
                raise ValueError("Changed physical budget")
            chunks[tensor.data_offset] = data.tobytes()
    return transfer.write_file(base_path(n), m.path(k), chunks)


def evaluate(gg, engine, n, cfg, ref, orders, updates, stats):
    import torch

    original = j.t.core.remember(engine)
    payload = m.x.panels(engine.tok, "cuda")["repeat"]
    intact = m.x.forward(j.t.core.backbone_of(engine), payload)
    held = j.d.r.pg.capture(engine, *payload)
    base = ref["files"][j.BASE]
    if m.x.differences(intact).square().sum(1).tolist() != ref["energy"]:
        raise ValueError("Changed held input")
    files = {}
    for method in ("control", *METHODS):
        k = key(n, method) if method != "control" else SIZES[n]
        if method == "control":
            order = torch.tensor(base["indices"], device="cuda")
            sha = base["sha256"]
            reader = gg.GGUFReader(str(base_path(n)))
        else:
            order = orders[method]
            sha = install(gg, n, k, order, updates[method], base["indices"])
            reader = gg.GGUFReader(str(m.path(k)))
        import bit_tensors

        book = {v.name: v for v in reader.tensors}
        edited, decoded, local = [], [], []
        if sum(int(v.n_elements) for v in book.values()) != base["parameters"]:
            raise ValueError("Changed parameter count")
        for i, ((g, u, w), idx, x) in enumerate(
            zip(original, order, held, strict=True)
        ):
            tensors = [book[name] for name in m.f.o.names(i)]
            if (
                method != "control"
                and tensors[2].data.tobytes() != updates[method][i].tobytes()
            ):
                raise ValueError("Failed packed matrix readback")
            a, b, c = [bit_tensors.decode(v, "cuda") for v in tensors]
            if (
                not torch.equal(g.index_select(0, idx), a)
                or not torch.equal(u.index_select(0, idx), b)
                or c.shape != (m.f.HIDDEN, n * BLOCK)
            ):
                raise ValueError("Inconsistent channel permutation")
            target = w.index_select(1, idx)
            edited.append((a, b, target))
            decoded.append((a, b, c))
            full = x.float() @ w.float().T
            z = x.float().index_select(1, idx)
            cut = z @ target.float().T
            after = z @ c.float().T
            local.append(
                [
                    float(v.square().sum())
                    for v in (after - cut, cut - full, after - full, full)
                ]
            )
        before = j.d.forward(engine, payload, intact, edited, order)
        after = j.d.forward(engine, payload, intact, decoded, order, check=True)
        if method == "control" and (
            before != base["unpacked"] or after != base["losses"]
        ):
            raise ValueError("Failed to reproduce prior deployment")
        files[k] = {
            **cfg["baseline"],
            "sha256": sha,
            "local": local,
            "unpacked": before,
            "losses": after,
            "order": digest(order.cpu().tolist()),
        }
        print("Verified", k, flush=True)
        del decoded, edited
    return {"files": files, "stats": stats, "energy": ref["energy"]}


def validate(n, cfg, data, ref):
    base = ref["files"][j.BASE]
    files = data["files"]
    if (
        set(files) != {SIZES[n], *(key(n, k) for k in METHODS)}
        or data["energy"] != ref["energy"]
        or len(data["stats"]) != m.COUNT
    ):
        raise ValueError("Incomplete slot trial")
    for layer in data["stats"]:
        if set(layer) != {"anchor", "random"}:
            raise ValueError("Missing sort control")
        for info in layer.values():
            if not (
                0 <= info["anchored"] <= info["total"] == m.f.HIDDEN * n
                and 0 <= info["held"] <= BLOCK * n
                and 0 <= info["stationary"] <= info["held"] * m.f.HIDDEN
                and 0 <= info["error"] <= info["fresh_error"] < math.inf
            ):
                raise ValueError("Invalid scale selection")
    if len({v["sha256"] for v in files.values()}) != len(files):
        raise ValueError("Repeated file")
    for k, v in files.items():
        path = base_path(n) if k == SIZES[n] else m.path(k)
        if (
            any(v[f] != base[f] for f in ("widths", "bytes", "parameters"))
            or path.stat().st_size != v["bytes"]
            or len(v["sha256"]) != 64
            or len(v["local"]) != m.COUNT
            or any(len(a) != 4 or a[-1] <= 0 for a in v["local"])
            or any(len(v[name]) != 32 for name in ("unpacked", "losses"))
            or any(
                not 0 <= z < math.inf
                for a in (*v["local"], v["unpacked"], v["losses"])
                for z in a
            )
        ):
            raise ValueError("Changed deployment or invalid measurements")
    if any(files[SIZES[n]][f] != base[f] for f in ("sha256", "losses", "unpacked")):
        raise ValueError("Changed control")
    if any(
        files[key(n, "anchor")][f] != files[key(n, "fresh")][f]
        for f in ("order", "unpacked")
    ):
        raise ValueError("Mismatched identical order control")
    if len({v["order"] for v in files.values()}) != 3:
        raise ValueError("Repeated order")


def checked(n):
    cfg, ref = config(n)
    doc = read(done(n))
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed slot trial")
    validate(n, cfg, doc["data"], ref)
    return doc["data"]


def run(n):
    import torch

    import card_focus

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg, ref = config(n)

    def verify():
        if (
            m.checksum(j.b.o.path(j.b.SOURCE)) != cfg["parent"]
            or m.checksum(base_path(n)) != cfg["baseline"]["sha256"]
        ):
            raise ValueError("Changed source")

    verify()
    with torch.no_grad(), card_focus.deployed(j.b.SOURCE) as (engine, gg):
        orders, updates, stats = prepare(gg, engine, n, cfg, ref)
        data = evaluate(gg, engine, n, cfg, ref, orders, updates, stats)
    verify()
    if config(n)[0] != cfg or any(
        m.checksum(m.path(k)) != v["sha256"]
        for k, v in data["files"].items()
        if k != SIZES[n]
    ):
        raise ValueError("Changed experiment")
    validate(n, cfg, data, ref)
    write(done(n), {"config": cfg, "data": data, "digest": digest(data)})
    checked(n)


def job(n):
    from campaign import Work

    source = wide.DONE if n == 24 else j.DONE
    return Work(
        f"channel-slots-{n}",
        done(n),
        ("./torch-run", "channel_slots.py", str(n)),
        (source,),
    )


def report():
    rows, stats = [], []
    for n, control in SIZES.items():
        if not done(n).exists():
            continue
        data = checked(n)
        base = data["files"][control]
        for method in ("anchor", "random"):

            def total(field, method=method, data=data):
                return sum(v[method][field] for v in data["stats"])

            stats.append(
                row(
                    m.ALL[key(n, method)],
                    f"{total('held'):,}",
                    f"{total('held') / (n * BLOCK * m.COUNT):.2%}",
                    f"{total('anchored') / total('total'):.2%}",
                    f"{total('stationary') / (total('held') * m.f.HIDDEN):.2%}",
                    f"{1 - total('error') / total('fresh_error'):.2%}",
                )
            )
        for k, v in data["files"].items():
            local = [
                math.sqrt(sum(z) / sum(a[3] for a in v["local"]))
                for z in list(zip(*v["local"], strict=True))[:3]
            ]
            rows.append(
                row(
                    m.ALL.get(k, "Individual 2.69B"),
                    *(f"{z:.5f}" for z in local),
                    *(f"{m.x.error(data, v[f]):.5f}" for f in ("unpacked", "losses")),
                    sum(a < b for a, b in zip(v["losses"], base["losses"], strict=True))
                    if k != control
                    else "–",
                    f"{v['parameters']:,}",
                    f"{v['bytes']:,}",
                )
            )
    if not rows:
        return []
    return [
        "### Does keeping the original scale groups help a physical cut?",
        "",
        "The [slot experiment](ACTIVATIONS.md#can-we-keep-the-scales-of-important-surviving-weights) starts with the same individual channel set at each width. Held counts channels in selected source blocks at their original position within the block. Old scales counts groups using the original scale bytes. Exact counts stationary coefficients that still match their decoded BF16 value. Reduction compares the weighted squared packing error against fresh encoding in that same order on the selection inputs.",
        "",
        "| File | Held | Share | Old scales | Exact | Reduction |",
        "|---|---:|---:|---:|---:|---:|",
        *stats,
        "",
        "On separate prompts, Packing measures only the change in projected output due to encoding. Cut compares the unencoded retained columns with all columns. Combined compares the stored columns with all columns. Each divides the root summed squared difference by the intact output norm on the same inputs. The last two errors measure the change in the response to 32 premise reversals across the whole network before and after packing. Better counts pairs with lower final error than individual selection in original channel order. Small numerical errors do not establish preserved behavior.",
        "",
        "| File | Packing | Cut | Combined | Before packing | After packing | Better /32 | Parameters | Bytes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("blocks", type=int, choices=SIZES)
    run(parser.parse_args().blocks)
