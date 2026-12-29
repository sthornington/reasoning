"""Repair sorted GGUFs using the overlap of reasoning and tool calibration fits."""

import math

import channel_slots as slots
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

j, m = slots.j, slots.m
pg = j.d.r.pg
METHODS = ("agree", "mean", "roll")
SPLIT = 64


def key(n, method):
    name = f"consensus-{n}-{method}"
    if name not in m.CONSENSUS:
        raise ValueError("Unknown fit")
    return name


def done(n):
    if n not in slots.SIZES:
        raise ValueError("Unexpected width")
    return j.ROOT / f"consensus-{n}.json"


def job(n):
    from campaign import Work

    return Work(
        f"channel-consensus-{n}",
        done(n),
        ("./torch-run", "channel_consensus.py", str(n)),
        (slots.done(n),),
    )


def config(n):
    cfg, ref = slots.config(n)
    source = slots.checked(n)
    base = source["files"][slots.key(n, "anchor")]
    if (
        cfg["positions"] != pg.SAMPLES
        or pg.SAMPLES != 16
        or pg.RIDGE != 0.25
        or pg.BOUND != 0.5
    ):
        raise ValueError("Scale protocol changed")
    return (
        {
            "version": 1,
            "parent": cfg["parent"],
            "base": base["sha256"],
            "blocks": n,
            "order": base["order"],
            "split": SPLIT,
            "samples": pg.SAMPLES,
            "ridge": pg.RIDGE,
            "bound": pg.BOUND,
            "source": digest(source),
            "calibration": cfg["calibration"],
        },
        ref["files"][j.BASE]["indices"],
        base,
        source["energy"],
    )


def combine(a, b):
    """Return multiplicative gains with matching per-row distance from identity."""
    import torch

    if (
        a.ndim != 2
        or a.shape != b.shape
        or a.size(1) < 2
        or not all(
            torch.isfinite(x).all() and (x - 1).abs().max() <= pg.BOUND for x in (a, b)
        )
    ):
        raise ValueError("Bad fit")
    x, y = a - 1, b - 1
    agreed = torch.where(
        x.sign() == y.sign(), x.sign() * torch.minimum(x.abs(), y.abs()), 0.0
    )
    avg = (x + y) / 2

    def norm(v):
        return torch.linalg.vector_norm(v, dim=1, keepdim=True)

    matched = avg * (norm(agreed) / norm(avg).clamp_min(1e-30)).clamp_max(1.0)
    return {
        "agree": 1 + agreed,
        "mean": 1 + matched,
        "roll": 1 + agreed.roll(a.size(1) // 2, 1),
    }


def fit(x, w, kept, compressed, split):
    """The extra group represents all missing contributions, including packing."""
    import torch

    if not 0 < split < len(x):
        raise ValueError("Need two calibration groups")
    fits = []
    for z in (x[:split], x[split:]):
        parts = j.t.contributions(z.index_select(1, kept), compressed, slots.BLOCK)
        missing = z.float() @ w.float().T - parts.sum(0)
        full = torch.cat([parts, missing[None]])
        fits.append(pg.gain_fit(full, [len(parts)])["block"])
        del full, parts
    return combine(*fits)


def verify_bytes(original, edited, gain):
    import numpy as np

    if (
        original.shape != edited.shape
        or original.dtype != np.uint8
        or edited.dtype != np.uint8
    ):
        raise ValueError("Changed tensor layout")
    a, b = (v.reshape(*gain.shape, 110) for v in (original, edited))
    before, after = (v[:, :, 108:].view("<f2").reshape(gain.shape) for v in (a, b))
    if (
        not np.array_equal(a[:, :, :108], b[:, :, :108])
        or not np.array_equal((before.astype("f4") * gain).astype("<f2"), after)
        or not np.isfinite(after).all()
    ):
        raise ValueError("Changed codes or wrong scale")
    return int((before != after).sum())


def tensors(gg, k):
    book = gg.GGUFReader(str(m.path(k)))
    return {v.name: v for v in book.tensors}


def prepare(gg, engine, cfg, indices):
    import torch

    import bit_tensors

    n = cfg["blocks"]
    book = tensors(gg, slots.key(n, "anchor"))
    ids, points = j.t.calibration(engine.tok, "cuda")
    if len(ids) != 136 or len(points[1]) != 200:
        raise ValueError("Changed calibration set")
    positions = pg.sample_points(points[1][-len(ids) :])
    xs = pg.capture(engine, ids, positions)
    orders, gains = [], []
    for i, (x, original, keep) in enumerate(
        zip(xs, j.t.core.remember(engine), indices, strict=True)
    ):
        w = original[2]
        importance = x.float().square().mean(0) * w.float().square().sum(0)
        order = slots.layout(ids.new_tensor(keep), importance)[1]
        before = [book[name] for name in m.f.o.names(i)]
        if before[2].tensor_type.name != "Q3_K":
            raise ValueError("Changed quantizer")
        a, b, c = [bit_tensors.decode(v, "cuda") for v in before]
        if not torch.equal(a, original[0].index_select(0, order)) or not torch.equal(
            b, original[1].index_select(0, order)
        ):
            raise ValueError("Changed channel map")
        gains.append(fit(x, w, order, c, cfg["split"] * cfg["samples"]))
        orders.append(order)
        print("Fitted", n, i, flush=True)
    if digest(torch.stack(orders).cpu().tolist()) != cfg["order"]:
        raise ValueError("Sorted channels do not reproduce")
    return orders, gains


def export(gg, n, method, gains):
    base = slots.key(n, "anchor")
    target = key(n, method)
    book = tensors(gg, base)
    chunks, counts = {}, []
    for i, values in enumerate(gains):
        v = book[m.f.o.names(i)[2]]
        gain = values[method].numpy()
        if gain.shape != (m.f.HIDDEN, n) or v.tensor_type.name != "Q3_K":
            raise ValueError("Unexpected segment")
        out = pg.replace_scales(v.data, gain)
        counts.append(verify_bytes(v.data, out, gain))
        chunks[v.data_offset] = out.tobytes()
    sha = slots.transfer.write_file(m.path(base), m.path(target), chunks)
    reloaded = tensors(gg, target)
    if set(reloaded) != set(book) or len(chunks) != m.COUNT:
        raise ValueError("Missing layer")
    for i, group in enumerate(gains):
        name = m.f.o.names(i)[2]
        v = reloaded[name]
        if (
            v.data_offset != book[name].data_offset
            or verify_bytes(book[name].data, v.data, group[method].numpy()) != counts[i]
        ):
            raise ValueError("Scale readback failed")
    return sha, counts


def local(x, w, keep, down, edited):
    """Only the correction moves. The original compressed output stays fixed."""
    if len(x) % 2:
        raise ValueError("Incomplete premise pair")
    full = x.float() @ w.float().T
    z = x.float().index_select(1, keep)
    before = z @ down.float().T
    actual = z @ edited.float().T
    delta = actual - before
    reversed_delta = delta.view(-1, 2, len(w)).flip(1).flatten(0, 1)
    return [
        float(v.square().sum())
        for v in (before - full, actual - full, before + reversed_delta - full, full)
    ]


def experiment(gg, engine, cfg, indices, base, energy):
    import torch

    import bit_tensors

    n = cfg["blocks"]
    orders, gains = prepare(gg, engine, cfg, indices)
    # Finish writing all files before looking at held responses.
    files = {}
    for method in METHODS:
        sha, counts = export(gg, n, method, gains)
        files[key(n, method)] = {
            **{k: base[k] for k in ("bytes", "parameters", "widths")},
            "sha256": sha,
            "changed": counts,
        }
    payload = m.x.panels(engine.tok, "cuda")["repeat"]
    intact = m.x.forward(j.t.core.backbone_of(engine), payload)
    held = pg.capture(engine, *payload)
    if m.x.differences(intact).square().sum(1).tolist() != energy:
        raise ValueError("Changed premise panel")
    original = j.t.core.remember(engine)
    source = tensors(gg, slots.key(n, "anchor"))
    baseline = [
        tuple(bit_tensors.decode(source[name], "cuda") for name in m.f.o.names(i))
        for i in range(m.COUNT)
    ]
    if j.d.forward(engine, payload, intact, baseline, orders) != base["losses"]:
        raise ValueError("Sorted deployment did not reproduce")
    for k, info in files.items():
        book = tensors(gg, k)
        if sum(int(v.n_elements) for v in book.values()) != base["parameters"]:
            raise ValueError("Unexpected size")
        matrices, layers = [], []
        for i, (old, cut, x, idx) in enumerate(
            zip(original, baseline, held, orders, strict=True)
        ):
            edited = tuple(
                bit_tensors.decode(book[name], "cuda") for name in m.f.o.names(i)
            )
            if not all(torch.equal(cut[a], edited[a]) for a in (0, 1)):
                raise ValueError("Changed input weights")
            matrices.append(edited)
            layers.append(local(x, old[2], idx, cut[2], edited[2]))
        info["local"] = layers
        info["losses"] = j.d.forward(
            engine, payload, intact, matrices, orders, check=True
        )
        print("Verified", k, flush=True)
    return {"files": files}


def validate(n, base, data):
    if set(data) != {"files"} or set(data["files"]) != {key(n, v) for v in METHODS}:
        raise ValueError("Missing control")
    hashes = {base["sha256"]}
    for k, doc in data["files"].items():
        if (
            set(doc)
            != {"parameters", "bytes", "widths", "sha256", "changed", "local", "losses"}
            or any(doc[x] != base[x] for x in ("bytes", "parameters", "widths"))
            or len(doc["sha256"]) != 64
            or doc["sha256"] in hashes
            or len(doc["changed"]) != m.COUNT
            or any(
                type(v) is not int or not 0 < v <= m.f.HIDDEN * n
                for v in doc["changed"]
            )
            or len(doc["local"]) != m.COUNT
            or len(doc["losses"]) != 32
            or any(
                len(x) != 4 or x[0] != b[2] or x[3] != b[3]
                for x, b in zip(doc["local"], base["local"], strict=True)
            )
            or any(
                not 0 <= v < math.inf
                for group in (*doc["local"], doc["losses"])
                for v in group
            )
            or m.path(k).stat().st_size != base["bytes"]
        ):
            raise ValueError("Invalid deployment")
        hashes.add(doc["sha256"])


def checked(n):
    cfg, _, base, _ = config(n)
    doc = read(done(n))
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed deployment record")
    validate(n, base, doc["data"])
    return doc["data"]


def run(n):
    import torch

    import card_focus

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg, indices, base, energy = config(n)

    def verify():
        if (
            m.checksum(j.b.o.path(j.b.SOURCE)) != cfg["parent"]
            or m.checksum(m.path(slots.key(n, "anchor"))) != cfg["base"]
        ):
            raise ValueError("Changed source")

    verify()
    with torch.no_grad(), card_focus.deployed(j.b.SOURCE) as (engine, gg):
        data = experiment(gg, engine, cfg, indices, base, energy)
    verify()
    if config(n)[0] != cfg or any(
        m.checksum(m.path(k)) != v["sha256"] for k, v in data["files"].items()
    ):
        raise ValueError("Changed file or selection")
    validate(n, base, data)
    write(done(n), {"config": cfg, "data": data, "digest": digest(data)})
    checked(n)


def swap_effect(layers):
    """Report small paired effects relative to the unedited squared error."""
    before, own, other, _ = map(sum, zip(*layers, strict=True))
    if before <= 0 or not all(math.isfinite(x) for x in (before, own, other)):
        raise ValueError("Missing error reference")
    return [
        f"{1e6 * (other - own) / before:+.2f}",
        sum(v[1] < v[2] for v in layers),
    ]


def changes(doc, before):
    local = [v[0] - v[1] for v in doc["local"]]
    final = [x - y for x, y in zip(before, doc["losses"], strict=True)]
    if len(local) != m.COUNT or len(final) != 32:
        raise ValueError("Incomplete layer or premise comparison")
    return local, final


def report():
    import capacity_report as c
    import slot_report

    rows, compare, tools = [], [], []
    studies, repeated = {}, []
    for n in slots.SIZES:
        if not done(n).exists():
            continue
        files = checked(n)["files"]
        _, _, base, energy = config(n)
        studies[n] = (
            energy,
            {k: changes(files[key(n, k)], base["losses"]) for k in METHODS},
        )
        target = key(n, "agree")
        for mode in c.c.TOOLS:
            tools.extend(
                slot_report.tool_comparison(slots.key(n, "anchor"), files, target, mode)
            )
        for k, doc in files.items():
            old, new, swapped, full = map(sum, zip(*doc["local"], strict=True))
            rows.append(
                row(
                    m.ALL[k],
                    f"{doc['parameters']:,}",
                    f"{doc['bytes']:,}",
                    f"{sum(doc['changed']):,}",
                    f"{math.sqrt(old / full):.5f}",
                    f"{math.sqrt(new / full):.5f}",
                    f"{math.sqrt(swapped / full):.5f}",
                    *swap_effect(doc["local"]),
                    sum(v[1] < v[0] for v in doc["local"]),
                    f"{math.sqrt(sum(doc['losses']) / sum(energy)):.5f}",
                )
            )
        unsorted = slots.SIZES[n]
        controls = {
            slots.key(n, "anchor"): base,
            unsorted: slots.checked(n)["files"][unsorted],
            **files,
        }
        for k, control in controls.items():
            if k == target:
                continue
            compare.append(
                row(
                    m.ALL[target],
                    c.LABELS[k],
                    *c.compare_errors(files[target]["losses"], control["losses"]),
                )
            )
    if not rows:
        return []
    if set(studies) == {19, 24}:
        if studies[24][0] != studies[19][0]:
            raise ValueError("Changed reference between widths")
        repeated = [
            "The original-order comparison includes both sorting and repair. To isolate just the repair, compare each method with the sorted baseline at its own width on the same layers and premise pairs. The two split columns count changes of opposite sign, labeled by the width that improved. Both files share a parent and calibration set.",
            "",
            "| Change | Error | Lower at both | Higher at both | Lower at 2.69B only | Lower at 2.39B only | Ties |",
            "|---|---|---:|---:|---:|---:|---:|",
            *(
                row(title, field, *slot_report.repeat_counts(a, b))
                for method, title in zip(
                    METHODS, ("Agreed", "Matched mean", "Rotated"), strict=True
                )
                for field, a, b in zip(
                    ("Local /26", "Final /32"),
                    studies[24][1][method],
                    studies[19][1][method],
                    strict=True,
                )
            ),
            "",
        ]
    return [
        "### Does agreement across tasks protect a sorted model?",
        "",
        "The [two calibration fits](ACTIVATIONS.md#can-agreement-across-tasks-repair-a-sorted-file) use separate reasoning and tool prompts. The agreed change keeps only the smaller movement in a common direction. The mean has the same change norm per output row before rounding. The rotation keeps the same changes but moves them to different groups. Changes count two-byte scale fields that differ after reload. All other bytes stay fixed.",
        "",
        "Before and After give relative output error at the original layer inputs on 32 separate premise pairs. Swapped moves the correction to the opposite premise. Swap cost gives the increase in squared error in parts per million of the unedited squared error. Own wins counts layers where the original correction beat the swapped one. Improved counts layers with lower error than before. Final measures the response to the change in premise through the full compressed model.",
        "",
        "| File | Parameters | Bytes | Changes | Before | After | Swapped | Swap cost ppm | Own wins /26 | Improved /26 | Final |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Positive reductions mean lower final response error. Paired intervals resample within task. These are activation checks. See the independent reasoning and tool tables for complete decisions.",
        "",
        "| File | Reference | Lower /32 | Reduction | 95% interval |",
        "|---|---|---:|---:|---:|",
        *compare,
        "",
        *repeated,
        *tools,
    ]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int, choices=slots.SIZES)
    run(parser.parse_args().n)
