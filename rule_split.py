"""Compress a trained rule adapter in the output subspace of its actual update."""

import math
from contextlib import ExitStack

import rule_fit as f
from inquiry import write
from skills_probe import digest
from width_study import read

s, r, dl = f.s, f.r, f.dl
PARENT = "rule-selected"
KEEP, REST, SVD = r.REDUCED
DONE = f.marker(KEEP)
RANK = dl.RANK // 2
ALPHA = dl.ALPHA // 2


def families(pairs):
    """Keep both opposing pairs from one family, in the fixed factor order."""
    qs = r.validate_cases()["train"]
    by_id = {row[0]: row for pair in pairs for row in pair}
    if len(by_id) != 2 * len(pairs) or not by_id.keys() <= {q.uid for q in qs}:
        raise ValueError("Repeated example or unrecognized teaching family")
    ordered, counts = [], []
    for domain in r.DOMAINS:
        n = 0
        for i in range(0, len(qs), 4):
            group = qs[i : i + 4]
            if group[0].domain != domain or not all(q.uid in by_id for q in group):
                continue
            rows = [by_id[q.uid] for q in group]
            for j, (q, (uid, text, label)) in enumerate(zip(group, rows, strict=True)):
                if (
                    text != q.prompt
                    or q.answer.casefold() != label.casefold()
                    or not uid.endswith(f"-{j // 2}-{j % 2}")
                    or label != rows[j ^ 3][2]
                ):
                    raise ValueError("Misaligned family")
            ordered.extend((rows[:2], rows[2:]))
            n += 1
        counts.append(n)
    if not min(counts):
        raise ValueError("Missing teaching domain")
    return ordered, counts


def configuration():
    meta = f.checked(PARENT)
    _, raw = f.configuration(PARENT)
    pairs, counts = families(raw)
    return {
        "version": 1,
        "parent": meta["sha256"],
        "source": meta["source"],
        "teacher": meta["teacher"],
        "families": digest(pairs),
        "coverage": counts,
        "layers": meta["layers"],
        "rank": RANK,
        "alpha": ALPHA,
        "tokens": r.TOKENS["train"],
    }, pairs


def inputs(tok, pairs, device):
    import torch

    records = f.encode(tok, pairs, False)
    seq = []
    for pair in records:
        j = f.distinguishing(*[a for _, a in pair])
        seq.extend(torch.tensor(q + a[:j], device=device) for q, a in pair)
    ids = torch.nn.utils.rnn.pad_sequence(
        seq, batch_first=True, padding_value=tok.pad_token_id
    )
    return ids, (
        torch.arange(len(seq), device=device),
        ids.new_tensor([len(u) - 1 for u in seq]),
    )


def load(gg, k, meta, device):
    import numpy as np
    import torch

    file = f.path(k)
    if f.checksum(file) != meta["sha256"]:
        raise ValueError("Wrong adapter bytes")
    book = gg.GGUFReader(str(file))
    rank = meta["rank"]
    if (
        float(book.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != meta["alpha"]
        or meta["alpha"] / rank != dl.ALPHA / dl.RANK
        or len(book.tensors) != len(meta["layers"]) * 2
    ):
        raise ValueError("Malformed or differently scaled adapter")
    tensors = {t.name: t.data for t in book.tensors}

    def factor(name, shape):
        v = tensors[name]
        if v.dtype != np.float16 or v.shape != shape or not np.isfinite(v).all():
            raise ValueError("Wrong adapter shape or type")
        return torch.from_numpy(v.copy()).to(device)

    return [
        (
            factor(s.t.b.f.o.names(i)[2] + ".lora_a", (rank, 6144)),
            factor(s.t.b.f.o.names(i)[2] + ".lora_b", (dl.HIDDEN, rank)),
        )
        for i in meta["layers"]
    ]


def interaction(values, counts):
    """One contrast per group, normalized to weight each task equally."""
    import torch

    if not counts or min(counts) < 1 or len(values) != 4 * sum(counts):
        raise ValueError("Missing counterfactuals")
    a, b, c, d = values.reshape(-1, 4, values.size(1)).unbind(1)
    return torch.cat(
        [x / math.sqrt(len(x)) for x in ((a - b - c + d) / 4).split(counts)]
    )


def reconstruction(source, pieces):
    """Relative Frobenius error without allocating a dense update."""
    import torch

    a, b = (x.double() for x in source)
    left = torch.cat([b, *(-y.double() for _, y in pieces)], 1)
    right = torch.cat([a, *(x.double() for x, _ in pieces)])
    # QR avoids catastrophic cancellation in the Gram matrix of the error.
    t = torch.linalg.qr(left, mode="r").R
    return float((t @ right).norm() / (t[:, : len(a)] @ a).norm())


def split(pair, x, counts):
    """Sort directions in the residual space, independent of the LoRA basis."""
    import torch

    a, b = (v.detach().cpu().double() for v in pair)
    if a.size(0) != dl.RANK or b.size(1) != dl.RANK:
        raise ValueError("Wrong source rank")
    q, upper = torch.linalg.qr(b)
    if torch.linalg.matrix_rank(upper) != dl.RANK:
        raise ValueError("Dependent adapter outputs")
    weight = upper @ a
    response = interaction(x.cpu().double() @ weight.T, counts)
    if torch.linalg.matrix_rank(response) < RANK:
        raise ValueError("Insufficient independent interactions")

    def basis(v):
        return torch.linalg.eigh(v @ v.T).eigenvectors.flip(1)

    directions = basis(response.T)
    bases = {
        KEEP: directions[:, :RANK],
        REST: directions[:, RANK:],
        SVD: basis(weight)[:, :RANK],
    }
    projected, energy = {}, {}
    for k, u in bases.items():
        p, out = u.T @ weight, q @ u
        energy[k] = [
            float((response @ u).square().sum() / response.square().sum()),
            float(p.square().sum() / weight.square().sum()),
        ]
        # Balance the two factors before rounding to float16.
        scale = p.norm(dim=1).sqrt()
        projected[k] = (p / scale[:, None], out * scale)
    raw_error = reconstruction((a, b), [projected[KEEP], projected[REST]])
    rounded = {k: (u.half(), v.half()) for k, (u, v) in projected.items()}
    error = reconstruction((a, b), [rounded[KEEP], rounded[REST]])
    if not (raw_error < 1e-10 and error < 0.002):
        raise ValueError("Complementary adapters did not reconstruct their parent")
    return rounded, {"energy": energy, "error": error, "raw_error": raw_error}


def train(body, gg, tok, cfg, pairs):
    import torch

    sites = cfg["layers"]
    batch = inputs(tok, pairs, "cuda")
    before = s.x.forward(body, batch)
    parent = load(gg, PARENT, f.checked(PARENT), "cuda")
    states = {}

    def record(i):
        def hook(module, args):
            if i in states:
                raise ValueError("Repeated layer")
            states[i] = args[0][batch[1]].cpu()

        return hook

    with ExitStack() as stack, f.install(body, sites, parent):
        for i in sites:
            proj = body.layers[i].mlp.down_proj
            stack.callback(proj.register_forward_pre_hook(record(i)).remove)
        s.x.forward(body, batch)
    if list(states) != sites or not torch.equal(before, s.x.forward(body, batch)):
        raise ValueError("Missing site or failed parent rollback")

    directions = {k: [] for k in r.REDUCED}
    layers = []
    for i, pair in zip(sites, parent, strict=True):
        pieces, info = split(pair, states[i], cfg["coverage"])
        layers.append({"site": i, **info})
        for k, value in pieces.items():
            directions[k].append(tuple(t.to("cuda") for t in value))
    files = {}
    for k, params in directions.items():
        dest = f.path(k)
        with f.install(body, sites, params):
            expected = s.x.forward(body, batch)
        dl.export(gg, dest, params, layers=sites, alpha=ALPHA)
        meta = {
            "rank": RANK,
            "alpha": ALPHA,
            "sha256": f.checksum(dest),
            "bytes": dest.stat().st_size,
            "layers": sites,
            "adapter_parameters": sum(u.numel() for pair in params for u in pair),
        }
        with f.install(body, sites, load(gg, k, meta, "cuda")):
            replay = s.x.forward(body, batch)
        if (
            not torch.equal(expected, replay)
            or torch.equal(before, replay)
            or not torch.equal(before, s.x.forward(body, batch))
        ):
            raise ValueError("Rank reduction replay or rollback failed")
        files[k] = meta
        print("Verified projection", k, meta["bytes"], flush=True)
    return {"layers": layers, "files": files}


def validate(cfg, data):
    if (
        [v["site"] for v in data["layers"]] != cfg["layers"]
        or set(data["files"]) != set(r.REDUCED)
        or len({v["sha256"] for v in data["files"].values()}) != len(r.REDUCED)
    ):
        raise ValueError("Missing layer or control")
    for layer in data["layers"]:
        vals = layer["energy"]
        if (
            not 0 <= layer["raw_error"] < 1e-10
            or not 0 <= layer["error"] < 0.002
            or set(vals) != set(r.REDUCED)
            or any(len(v) != 2 for v in vals.values())
            or not all(0 <= x <= 1.00000001 for v in vals.values() for x in v)
            or any(not math.isclose(a + b, 1) for a, b in zip(vals[KEEP], vals[REST]))
            or vals[KEEP][0] < vals[SVD][0] - 1e-8
            or vals[SVD][1] < vals[KEEP][1] - 1e-8
        ):
            raise ValueError("Inconsistent subspace partition")
    count = len(cfg["layers"]) * (6144 + dl.HIDDEN) * RANK
    for k, meta in data["files"].items():
        if (
            meta["layers"] != cfg["layers"]
            or (meta["rank"], meta["alpha"]) != (RANK, ALPHA)
            or meta["adapter_parameters"] != count
            or meta["bytes"] != f.path(k).stat().st_size
            or not 2 * count <= meta["bytes"] < 4 * count
            or meta["sha256"] != f.checksum(f.path(k))
        ):
            raise ValueError("Invalid rank-four file")


def checked():
    cfg, _ = configuration()
    doc = read(DONE)
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed adapter partition")
    validate(cfg, doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "rule-rank-four",
        DONE,
        ("./torch-run", "rule_split.py"),
        (f.marker(PARENT), s.DONE, r.marker("teacher", "train")),
    )


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg, pairs = configuration()
    s.check_files(cfg["source"])
    with (
        torch.no_grad(),
        card_focus.deployed(s.t.b.SOURCE) as (engine, gg),
        s.recipient(engine, gg) as body,
    ):
        data = train(body, gg, engine.tok, cfg, pairs)
    s.check_files(cfg["source"])
    if cfg != configuration()[0]:
        raise ValueError("Training conditions changed")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
