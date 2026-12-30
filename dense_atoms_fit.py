"""Infer a rank-one decision edit from correct puzzle answers or explicit truth labels."""

import math
from pathlib import Path

import dense_atoms as a
import dense_output_fit as base
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

DONE = a.ROOT / "fit.json"
SEED = 372037
DECAY = 0.00005
OUTCOME, SHUFFLE, BITS = ARMS = ("outcome", "shuffle", "explicit")
OFFSET = "threshold"


def path(k):
    if k not in ARMS:
        raise ValueError(k)
    return a.ROOT / (k + ".gguf")


def config():
    return {
        "version": 1,
        "training": read(a.DONE)["digest"],
        "guard": read(base.f.marker(a.d.PACKED))["sha256"],
        "probe": a.config(),
        "seed": SEED,
        "decay": DECAY,
        "source": checksum(Path(__file__)),
    }


def truth(parts):
    names, _, claims = parts
    return [
        (name in claim.split("[")[1].split("]")[0].split(", ")) != ("not one" in claim)
        for name in names
        for claim in claims
    ]


def exact_count(logits, need):
    """Bernoulli convolution per possible holder. No membership labels."""
    import torch
    import torch.nn.functional as fn

    prob = logits.sigmoid()
    counts = torch.ones_like(prob[..., :1])
    for p in prob.split(1, dim=-1):
        counts = fn.pad(counts * (1 - p), (0, 1)) + fn.pad(counts * p, (1, 0))
    return counts.gather(-1, need[:, None, None].expand(-1, 4, 1)).squeeze(-1)


def fit(z, scores, index, need, winner, *, labels=None):
    import torch
    import torch.nn.functional as fn

    z, scores, index, need, winner = map(
        torch.as_tensor, (z, scores, index, need, winner)
    )
    target = fn.one_hot(winner, 4).bool()
    w = torch.zeros(z.shape[1], dtype=z.dtype, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w], max_iter=180, line_search_fn="strong_wolfe", tolerance_change=1e-10
    )

    def closure():
        opt.zero_grad()
        logits = scores + z @ w
        if labels is None:
            p = exact_count(logits[index], need).clamp(1e-12, 1 - 1e-12)
            loss = -p[target].log().mean() - (-p[~target]).log1p().mean()
        else:
            loss = fn.binary_cross_entropy_with_logits(
                logits, torch.as_tensor(labels, dtype=z.dtype)
            )
        loss = loss + DECAY * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    if not torch.isfinite(closure()):
        raise ValueError("Nonfinite fit")
    return w.detach().numpy()


def basis(gg, tables, n):
    import numpy as np

    f = base.f
    guards = np.memmap(
        f.binary(a.d.PACKED), dtype="<f4", mode="r", shape=(768, f.native.STRIDE // 4)
    )
    h = base.hidden(gg, tables, 25, guards[:512, 25 * 6144 : 25 * 6144 + 3072]).astype(
        "d"
    )
    u = np.linalg.qr(h.T, mode="reduced")[0]
    raw = np.memmap(a.TRACE, dtype="<f4", mode="r", shape=(n, 11520))
    x = raw[:, :8448].astype("d") / np.sqrt(
        np.mean(raw[:, 8448:].astype("d") ** 2, axis=1, keepdims=True) + 1.0e-5
    )
    z = x - (x @ u) @ u.T
    scale = np.linalg.norm(z) / math.sqrt(n)
    table = tables[a.d.bits.VOCAB]
    words = gg.dequantize(
        table.data.reshape(131072, -1)[list(a.IDS)], table.tensor_type
    ).astype("d")
    v = words * tables["output_norm.weight"].data.ravel()
    target = np.array([0.5, -0.5] + [0.0] * 9)
    b = v.T @ np.linalg.solve(v @ v.T, target)
    if not np.allclose(v @ b, target):
        raise ValueError("Output directions not isolated")
    return z / scale, scale, b, h, x


def build(gg, tables, rows):
    import numpy as np

    import rule_vote_rank as save

    train, items = a.train()
    loc = {p: i for i, p in enumerate(items)}
    idx = np.array([[loc[p] for p in a.prompts(t)] for t, _ in train]).reshape(-1, 4, 4)
    need = np.array([t[1] for t, _ in train])
    winner = np.array([w for _, w in train])
    shuffled = winner.copy()
    rng = np.random.default_rng(SEED)
    for n in np.unique(need):
        shuffled[need == n] = rng.permutation(winner[need == n])
    scores = np.array([s[0] - s[1] for _, _, s in rows])
    z, scale, b, h, x = basis(gg, tables, len(items))
    weights = {
        k: fit(z, scores, idx, need, w) / scale
        for k, w in ((OUTCOME, winner), (SHUFFLE, shuffled))
    }
    # Same weak supervision, with only one shared bias as the trainable parameter.
    bias = float(fit(np.ones((len(items), 1)), scores, idx, need, winner)[0])
    # Only the explicit control sees labels for individual judgments.
    labels = {
        p: y
        for parts, _ in train
        for p, y in zip(a.prompts(parts), truth(parts), strict=True)
    }
    y = np.array([labels[p] for p in items])
    weights[BITS] = fit(z, scores, idx, need, winner, labels=y) / scale

    def metric(m):
        ok = (m > 0) == y
        return [int(ok.sum()), int(ok[idx].all(axis=(1, 2)).sum())]

    files = {}
    for k, w in weights.items():
        stem = "blk.25.ffn_down.weight.lora_"
        left = w.reshape(1, -1).astype("<f2")
        right = (b[:, None] / 8.0).astype("<f2")  # save_adapter writes alpha 8, rank 1
        if any(not np.isfinite(v).all() or not v.any() for v in (left, right)):
            raise ValueError("Invalid factors")
        save.save_adapter(gg, path(k), {stem + "a": left, stem + "b": right}, 2)
        v = left.ravel().astype("d")
        files[k] = {
            "bytes": path(k).stat().st_size,
            "sha256": checksum(path(k)),
            "train": metric(scores + x @ v),
            "guard_max": float(np.abs(h @ v).max()),
            "shift": float(np.mean(x @ v)),
        }
    return {
        "files": files,
        "baseline": metric(scores),
        "bias": bias,
        OFFSET: metric(scores + bias),
    }


def records(file=DONE):
    doc = read(file)
    data = doc["data"]
    files = data["files"]
    if (
        doc["config"] != config()
        or digest(data) != doc["digest"]
        or set(files) != set(ARMS)
        or not math.isfinite(data["bias"])
        or len({v["sha256"] for v in files.values()}) != 3
        or any(
            checksum(path(k)) != v["sha256"] or path(k).stat().st_size != v["bytes"]
            for k, v in files.items()
        )
    ):
        raise ValueError("Invalid atomic fit")
    return data


def main():
    if DONE.exists():
        records()
        return
    import torch

    import bit_tensors

    torch.set_num_threads(2)
    cfg = config()
    base.f.checked(a.d.PACKED)
    tr = a.checked()
    gg = bit_tensors.library()
    model = a.t.model(a.t.BASE)
    if checksum(model) != cfg["probe"]["model"]:
        raise ValueError("Changed recipient")
    tables = {v.name: v for v in gg.GGUFReader(str(model)).tensors}
    data = build(gg, tables, tr["rows"])
    if config() != cfg or checksum(model) != cfg["probe"]["model"]:
        raise ValueError("Changed inputs")
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    records(tmp)
    tmp.replace(DONE)
    print(
        data["baseline"],
        data["bias"],
        data[OFFSET],
        {k: v["train"] for k, v in data["files"].items()},
    )


if __name__ == "__main__":
    main()
