"""Use paired activation interventions to select direct edits to Q3_K levels."""

import math
import shutil
from contextlib import contextmanager
from statistics import mean

import capacity_lessons as lessons
import channel_joint as joint
from inquiry import write
from skills_probe import digest
from width_study import read

m, t, x = lessons.m, lessons.t, lessons.x
BASE = joint.BASE
CHOSEN, QUIET, REVERSE = m.LEVELS
COUNTS = (1, 4, 16, 64)
DONE = m.ROOT / "levels.json"
P = lessons.PER
BATCH = 4


def config():
    base = joint.checked()["files"][BASE]
    if digest(lessons.examples()) != lessons.LESSONS:
        raise ValueError("Changed teacher calibration")
    return {
        "version": 1,
        "base": {k: base[k] for k in ("sha256", "widths", "parameters", "bytes")},
        "cases": lessons.LESSONS,
        "batch": BATCH,
        "depth": [list(v) for v in x.RANGES],
        "grid": list(COUNTS),
    }


def layer_effect(values):
    return [u - v for u, v in zip(values["sufficient"], values["control"], strict=True)]


def select(scan, ranges=x.RANGES):
    effects = {int(i): mean(layer_effect(item)) for i, item in scan.items()}
    top, quiet = [], []
    for low, high in ranges:
        chosen = max(range(low, high), key=effects.get)
        top.append(chosen)
        quiet.append(
            min(
                (i for i in range(low, high) if i != chosen),
                key=lambda i: abs(effects[i]),
            )
        )
    return {CHOSEN: top, QUIET: quiet, REVERSE: top.copy()}


def exchange(pos, donor):
    if donor not in ("sufficient", "control"):
        raise ValueError("Unknown activation control")

    def hook(module, args, out):
        # Verdict, database, web. Each consecutive pair reverses the inequality.
        a = out[pos]
        if len(a) != 3 * P:
            raise ValueError("Missing evidence states")
        result = out.clone()
        if donor == "sufficient":
            substitute = a[:P].repeat(2, 1)
        else:
            substitute = a[P:].unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
        result[pos[0][P:], pos[1][P:]] = substitute
        return result

    return hook


def scan(engine, examples, sites):
    import torch
    import torch.nn.functional as F

    body = t.core.backbone_of(engine)
    enc = examples[: 3 * P]
    for i, (_, answer) in enumerate(enc[P:]):
        if answer != enc[P + (i ^ 1)][1]:
            raise ValueError("Changed control target")
    if len({a[0] for _, a in enc[P:]}) != 2:
        raise ValueError("Expected two command verbs")
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(p, device="cuda") for p, _ in enc],
        batch_first=True,
        padding_value=engine.tok.pad_token_id,
    )
    pos = (
        torch.arange(len(enc), device=ids.device),
        ids.new_tensor([len(p) - 1 for p, _ in enc]),
    )
    labels = ids.new_tensor([a[0] for _, a in enc[P:]])
    cache, baseline = x.trace(body, (ids, pos))

    def loss(states):
        return F.cross_entropy(
            engine.model.lm_head(states[P:]).float(), labels, reduction="none"
        )

    base = loss(baseline)
    records = {}
    for i in sites:
        values = {}
        for cond in ("sufficient", "control"):
            handle = body.layers[i].mlp.register_forward_hook(exchange(pos, cond))
            try:
                out = x.suffix(body, cache, pos, i)
                if i == sites[0] and not torch.equal(out, x.forward(body, (ids, pos))):
                    raise ValueError("Changed cached exchange")
                values[cond] = (loss(out) - base).tolist()
            finally:
                handle.remove()
        records[str(i)] = values
        print("Checked site", i, flush=True)
    if not torch.equal(baseline, x.forward(body, (ids, pos))):
        raise ValueError("Failed exchange rollback")
    return records


def gradients(engine, encoded, sites, objective=None, *, auxiliary=None):
    import torch
    import torch.nn.functional as F

    import rule_fit

    body = t.core.backbone_of(engine)
    weights = [body.layers[i].mlp.down_proj.weight for i in sites]
    if any(w.requires_grad for w in weights):
        raise ValueError("Unfrozen student")
    result = {
        i: torch.zeros_like(w, dtype=torch.float32)
        for i, w in zip(sites, weights, strict=True)
    }
    try:
        with torch.enable_grad():
            for w in weights:
                w.requires_grad_(True)
            for offset in range(0, len(encoded), BATCH):
                rows = encoded[offset : offset + BATCH]
                values, labels = rule_fit.predict(engine, rows)
                losses = F.cross_entropy(values, labels, reduction="none")
                lengths = [len(a) for _, a in rows]
                if objective is None:
                    score = torch.stack([v.mean() for v in losses.split(lengths)]).sum()
                else:
                    score = objective(
                        losses, values.detach().argmax(1) == labels, lengths
                    )
                if auxiliary is not None:
                    score = score + auxiliary(values, lengths, offset)
                grad = torch.autograd.grad(score, weights)
                for i, g in zip(sites, grad, strict=True):
                    result[i].add_(g, alpha=1 / len(encoded))
                print("Teacher examples", offset + len(rows), flush=True)
    finally:
        for w in weights:
            w.requires_grad_(False)
    return result


def directions(levels, steps, grad, count):
    import torch

    values = grad.float() * steps.float()
    if (
        levels.shape != values.shape
        or values.ndim != 2
        or not 0 < count <= values.shape[1]
        or not torch.isfinite(values).all()
    ):
        raise ValueError("Invalid derivative")
    score = values.abs().masked_fill((levels <= -4) | (levels >= 3), -1)
    best, indices = score.topk(count, dim=1, sorted=True)
    if best.min() <= 0:
        raise ValueError("Insufficient reversible entries")
    change = -values.gather(1, indices).sign().to(torch.int8)
    return indices, change


def proposed(entry, count, reverse=False):
    import torch

    _, levels, step, indices, change = entry
    if not 0 < count <= indices.shape[1]:
        raise ValueError("Invalid number of changes")
    shifts = change[:, :count] * (-1 if reverse else 1)
    next_codes = levels.scatter_add(1, indices[:, :count], shifts)
    if (
        next_codes.min() < -4
        or next_codes.max() > 3
        or not torch.all((next_codes != levels).sum(1) == count)
    ):
        raise ValueError("Invalid code levels")
    return next_codes, (next_codes * step).bfloat16()


def prepare(gg, book, body, grads, count=COUNTS[-1]):
    import torch

    import code_fit as codec

    tensors = {v.name: v for v in book.tensors}
    edits = {}
    for i, grad in grads.items():
        tensor = tensors[m.f.o.names(i)[2]]
        if tensor.tensor_type.name != "Q3_K":
            raise ValueError("Not a three-bit tensor")
        raw = torch.from_numpy(tensor.data.reshape(m.f.HIDDEN, -1).copy()).to(
            grad.device
        )
        levels, step = codec.unpack(raw)
        if not torch.equal(raw, codec.repack(raw, levels)) or not torch.equal(
            (levels * step).bfloat16(), body.layers[i].mlp.down_proj.weight
        ):
            raise ValueError("Original code round trip failed")
        edits[i] = (raw, levels, step, *directions(levels, step, grad, count))
    return edits


@contextmanager
def apply(body, weights):
    import torch

    original = {}
    try:
        for i, new in weights.items():
            layer = body.layers[i].mlp.down_proj
            original[i] = layer.weight
            layer.weight = torch.nn.Parameter(new, requires_grad=False)
        yield
    finally:
        for i, old in original.items():
            body.layers[i].mlp.down_proj.weight = old


def export(gg, book, key, sites, edits, count, *, source=BASE):
    import numpy as np
    import torch

    import code_fit as codec

    src, dest = m.path(source), m.path(key)
    if src == dest:
        raise ValueError("Source and destination must be distinct")
    tmp = dest.with_suffix(".partial")
    shutil.copyfile(src, tmp)
    tensors = {v.name: v for v in book.tensors}
    changed = {}
    weights = {}
    with tmp.open("r+b") as stream:
        for i in sites:
            entry = edits[i]
            name = m.f.o.names(i)[2]
            tensor = tensors[name]
            codes, weights[i] = proposed(entry, count, key == REVERSE)
            packed = codec.repack(entry[0], codes)
            if not torch.equal(
                packed.view(-1, 110)[:, 96:], entry[0].view(-1, 110)[:, 96:]
            ):
                raise ValueError("Changed quantization scale")
            changed[name] = (packed.cpu().numpy(), (codes * entry[2]).cpu().numpy())
            stream.seek(tensor.data_offset)
            if stream.write(memoryview(changed[name][0]).cast("B")) != tensor.n_bytes:
                raise ValueError("Short code write")
    check = gg.GGUFReader(str(tmp))
    if tmp.stat().st_size != src.stat().st_size or not np.array_equal(
        check.data[: check.data_offset], book.data[: book.data_offset]
    ):
        raise ValueError("Changed header or bytes")
    for a, z in zip(book.tensors, check.tensors, strict=True):
        if a.name != z.name:
            raise ValueError("Changed tensor inventory")
        if a.name not in changed:
            if not np.array_equal(a.data, z.data):
                raise ValueError("Unintended weight change")
        else:
            raw, expected = changed[a.name]
            actual = z.data.reshape(m.f.HIDDEN, -1)
            if not np.array_equal(raw, actual) or not np.array_equal(
                gg.dequantize(actual, z.tensor_type), expected
            ):
                raise ValueError("Failed independent decoding")
    tmp.replace(dest)
    return weights


def execute(engine, gg, cfg):
    import torch

    import transfer

    body = t.core.backbone_of(engine)
    head = engine.model.lm_head
    groups = lessons.examples()
    encoded = [[transfer.encode(engine.tok, r) for r in group] for group in groups]
    panels = [lessons.payload(engine.tok, group, "cuda") for group in groups]

    def measure(panel):
        batch, labels, lengths = panel
        return lessons.measure(head, x.forward(body, batch), labels, lengths)

    def results():
        return [measure(panel) for panel in panels]

    original = x.forward(body, panels[0][0])
    files = {}
    with t.rollback(engine):
        book = gg.GGUFReader(str(m.path(BASE)))
        baseline = m.decode(gg, BASE)
        t.core.restore(engine, baseline)
        clean = x.forward(body, panels[0][0])
        fit = scan(engine, encoded[0], list(range(m.COUNT)))
        sites = select(fit)
        all_sites = sorted(sites[CHOSEN] + sites[QUIET])
        grads = gradients(engine, encoded[0], all_sites)
        edits = prepare(gg, book, body, grads)
        del grads
        grid = {}
        for size in COUNTS:
            weights = {i: proposed(edits[i], size)[1] for i in sites[CHOSEN]}
            with apply(body, weights):
                grid[str(size)] = measure(panels[0])
            print("Selection", size, mean(grid[str(size)]["all"]), flush=True)
        count = min(COUNTS, key=lambda n: mean(grid[str(n)]["all"]))
        check = scan(engine, encoded[1], all_sites)
        if not torch.equal(clean, x.forward(body, panels[0][0])):
            raise ValueError("Failed gradient or selection rollback")
        losses = {BASE: results()}
        for key, chosen in sites.items():
            weights = export(gg, book, key, chosen, edits, count)
            with apply(body, weights):
                expected = x.forward(body, panels[1][0])
            t.core.restore(engine, m.decode(gg, key))
            if not torch.equal(expected, x.forward(body, panels[1][0])):
                raise ValueError("Failed exported intervention replay")
            losses[key] = results()
            files[key] = {**cfg["base"], "sha256": m.checksum(m.path(key))}
            t.core.restore(engine, baseline)
            if not torch.equal(clean, x.forward(body, panels[0][0])):
                raise ValueError("Recipient rollback failed")
            print(key, "checked", flush=True)
    if not torch.equal(original, x.forward(body, panels[0][0])):
        raise ValueError("Parent rollback failed")
    return {
        "fit": fit,
        "check": check,
        "sites": sites,
        "grid": grid,
        "count": count,
        "files": files,
        "losses": losses,
    }


def validate(cfg, data):
    def valid(v):
        if set(v) != {"all", "first"} or any(
            len(row) != lessons.COUNT or any(not 0 <= e < math.inf for e in row)
            for row in v.values()
        ):
            raise ValueError("Changed per-example costs")

    if set(data["fit"]) != set(map(str, range(m.COUNT))):
        raise ValueError("Incomplete discovery")
    sites = select(data["fit"])
    if sites != data["sites"] or set(data["check"]) != set(
        map(str, sites[CHOSEN] + sites[QUIET])
    ):
        raise ValueError("Wrong sites")
    for scan_result in (data["fit"], data["check"]):
        for v in scan_result.values():
            if set(v) != {"sufficient", "control"} or any(
                len(r) != 2 * P or not all(math.isfinite(x0) for x0 in r)
                for r in v.values()
            ):
                raise ValueError("Changed intervention results")
    grid = data["grid"]
    if set(grid) != set(map(str, COUNTS)):
        raise ValueError("Missing edit count")
    for v in grid.values():
        valid(v)
    count = min(COUNTS, key=lambda n: mean(grid[str(n)]["all"]))
    if count != data["count"] or grid[str(count)] != data["losses"][CHOSEN][0]:
        raise ValueError("Failed selected calibration replay")
    if set(data["losses"]) != {BASE, *m.LEVELS} or set(data["files"]) != set(m.LEVELS):
        raise ValueError("Incomplete controls")
    for pair in data["losses"].values():
        if len(pair) != 2:
            raise ValueError("Missing check split")
        for v in pair:
            valid(v)
    hashes = {cfg["base"]["sha256"]}
    for key, meta in data["files"].items():
        if (
            meta != {**cfg["base"], "sha256": meta["sha256"]}
            or m.path(key).stat().st_size != meta["bytes"]
            or len(meta["sha256"]) != 64
            or meta["sha256"] in hashes
        ):
            raise ValueError("Changed file budget or duplicate")
        hashes.add(meta["sha256"])


def checked():
    doc = read(DONE)
    cfg = config()
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed code results")
    validate(cfg, doc["data"])
    return doc["data"]


def job():
    import rule_switch
    from campaign import Work

    return Work(
        "level-weights",
        DONE,
        ("./torch-run", "capacity_codes.py"),
        (
            joint.DONE,
            rule_switch.marker("teacher", "train"),
            m.ROOT / BASE / "direct.json",
        ),
    )


def run():
    import torch

    import card_focus

    cfg = config()
    torch.set_num_threads(2)
    if m.checksum(m.path(BASE)) != cfg["base"]["sha256"]:
        raise ValueError("Wrong uniform model")
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        data = execute(engine, gg, cfg)
    if config() != cfg or any(
        m.checksum(m.path(k)) != v["sha256"]
        for k, v in {BASE: cfg["base"], **data["files"]}.items()
    ):
        raise ValueError("Changed model")
    validate(cfg, data)
    write(DONE, {"config": cfg, "digest": digest(data), "data": data})
    checked()


if __name__ == "__main__":
    run()
